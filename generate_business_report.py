from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "engine_data.csv"
FIG_DIR = ROOT / "predictive_maintenance" / "figures"
MODEL_DIR = ROOT / "predictive_maintenance" / "models"
EXPERIMENT_DIR = ROOT / "predictive_maintenance" / "experiments"
REPORT_DIR = ROOT / "predictive_maintenance" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = REPORT_DIR / "Predictive_Maintenance_Business_Report_Saravanan_K_A.docx"

NAVY = "17365D"
BLUE = "2E75B6"
LIGHT_BLUE = "D9EAF7"
LIGHT_GRAY = "F2F2F2"
WHITE = "FFFFFF"
DARK_GRAY = "404040"


def clean_and_engineer(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data.columns = (
        data.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    pressure = ["lub_oil_pressure", "fuel_pressure", "coolant_pressure"]
    temperature = ["lub_oil_temp", "coolant_temp"]
    features = data.drop(columns=["engine_condition"]).copy()
    features["temperature_difference"] = features["coolant_temp"] - features["lub_oil_temp"]
    features["mean_temperature"] = features[temperature].mean(axis=1)
    features["mean_pressure"] = features[pressure].mean(axis=1)
    features["pressure_range"] = features[pressure].max(axis=1) - features[pressure].min(axis=1)
    rpm = features["engine_rpm"].clip(lower=1)
    features["lub_oil_pressure_per_1000_rpm"] = features["lub_oil_pressure"] * 1000 / rpm
    features["fuel_pressure_per_1000_rpm"] = features["fuel_pressure"] * 1000 / rpm
    features["rpm_fuel_pressure_interaction"] = features["engine_rpm"] * features["fuel_pressure"]
    features["engine_condition"] = data["engine_condition"].astype(int)
    return features


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text, bold=False, color=DARK_GRAY, size=9) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(str(text))
    run.bold = bold
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc: Document, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        set_cell_shading(table.rows[0].cells[i], NAVY)
        set_cell_text(table.rows[0].cells[i], header, bold=True, color=WHITE, size=9)
    for r_idx, row in enumerate(rows):
        cells = table.add_row().cells
        fill = WHITE if r_idx % 2 == 0 else LIGHT_GRAY
        for i, value in enumerate(row):
            set_cell_shading(cells[i], fill)
            set_cell_text(cells[i], value, size=8.5)
    if widths:
        for row in table.rows:
            for idx, width in enumerate(widths):
                row.cells[idx].width = Inches(width)
    doc.add_paragraph()
    return table


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor.from_string(DARK_GRAY)


def add_figure(doc: Document, path: Path, caption: str, width=6.3) -> None:
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def add_bullets(doc: Document, items) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        p.add_run(item)


def add_numbered(doc: Document, items) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(4)
        p.add_run(item)


def add_page_number(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Predictive Maintenance Business Report  |  ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    p._p.append(field)


def add_toc(doc: Document) -> None:
    p = doc.add_paragraph()
    run = p.add_run()
    fld_char = OxmlElement("w:fldChar")
    fld_char.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = 'TOC \\o "1-3" \\h \\z \\u'
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "Right-click and select Update Field to refresh the table of contents."
    fld_sep.append(text)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char, instr_text, fld_sep, fld_end])


def add_hyperlink(paragraph, text: str, url: str) -> None:
    part = paragraph.part
    rel_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rel_id)
    run = OxmlElement("w:r")
    run_props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), BLUE)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    run_props.extend([color, underline])
    run.append(run_props)
    text_node = OxmlElement("w:t")
    text_node.text = text
    run.append(text_node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    add_page_number(section)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor.from_string(DARK_GRAY)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.08

    for name, size, color in [
        ("Title", 28, NAVY),
        ("Heading 1", 18, NAVY),
        ("Heading 2", 14, BLUE),
        ("Heading 3", 11, DARK_GRAY),
    ]:
        style = styles[name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = True

    if "Callout" not in styles:
        callout = styles.add_style("Callout", WD_STYLE_TYPE.PARAGRAPH)
        callout.font.name = "Aptos"
        callout.font.size = Pt(11)
        callout.font.bold = True
        callout.font.color.rgb = RGBColor.from_string(NAVY)
        callout.paragraph_format.left_indent = Inches(0.25)
        callout.paragraph_format.right_indent = Inches(0.25)
        callout.paragraph_format.space_before = Pt(8)
        callout.paragraph_format.space_after = Pt(8)


def main() -> None:
    raw = pd.read_csv(DATA_PATH)
    data = clean_and_engineer(raw)
    target = data["engine_condition"]
    features = data.drop(columns=["engine_condition"])
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )

    model = joblib.load(MODEL_DIR / "random_forest_best.joblib")
    predictions = model.predict(x_test)
    cm = confusion_matrix(y_test, predictions)

    metadata = json.loads(
        (MODEL_DIR / "huggingface_random_forest" / "model_metadata.json").read_text()
    )
    cv_results = pd.read_csv(EXPERIMENT_DIR / "random_forest_cv_results.csv")
    class_report = pd.read_csv(
        EXPERIMENT_DIR / "random_forest_classification_report.csv", index_col=0
    )

    feature_importance = pd.DataFrame(
        {"Feature": features.columns, "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=False)
    importance_path = FIG_DIR / "random_forest_feature_importance.png"
    plt.figure(figsize=(9, 5.5))
    top = feature_importance.head(10).sort_values("Importance")
    plt.barh(top["Feature"], top["Importance"], color="#2E75B6")
    plt.xlabel("Random Forest Importance")
    plt.title("Top 10 Model Feature Importances")
    plt.tight_layout()
    plt.savefig(importance_path, dpi=180, bbox_inches="tight")
    plt.close()

    doc = Document()
    configure_document(doc)

    # Cover page
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(65)
    r = p.add_run("PREDICTIVE MAINTENANCE\nFOR ENGINE SYSTEMS")
    r.bold = True
    r.font.name = "Aptos Display"
    r.font.size = Pt(28)
    r.font.color.rgb = RGBColor.from_string(NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Business Report")
    r.font.size = Pt(18)
    r.font.color.rgb = RGBColor.from_string(BLUE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(45)
    p.add_run("Prepared by\n").bold = True
    p.add_run("Saravanan K. A.\n\n")
    p.add_run("Report date\n").bold = True
    p.add_run(date(2026, 6, 21).strftime("%d %B %Y"))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(65)
    r = p.add_run(
        "Classification of engine operating condition using sensor data, "
        "engineered features, Random Forest modeling, MLflow experiment tracking, "
        "and Hugging Face model registration."
    )
    r.italic = True
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor.from_string(DARK_GRAY)

    doc.add_page_break()
    doc.add_heading("Table of Contents", level=1)
    add_toc(doc)
    doc.add_page_break()

    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(
        "Unexpected engine failures create repair costs, operational downtime, and safety "
        "risk. This project evaluates whether routinely collected engine sensor readings "
        "can identify an engine's operating condition early enough to support predictive "
        "maintenance decisions."
    )
    doc.add_paragraph(
        "A Random Forest classifier was trained on 15,628 records and evaluated on an "
        "independent test set of 3,907 records. Thirty-two parameter combinations were "
        "tested using five-fold stratified cross-validation and tracked in MLflow. The "
        "selected model achieved 66.42% accuracy, 75.85% F1-score for condition 1, and "
        "68.90% ROC-AUC."
    )
    callout = doc.add_paragraph(style="Callout")
    callout.add_run(
        "Decision message: the model provides a useful screening baseline, but it should "
        "support—not replace—maintenance judgement because class 0 recall is only 37.05%."
    )
    add_table(
        doc,
        ["Measure", "Result", "Business interpretation"],
        [
            ["Records", "19,535", "Sufficient volume for a baseline model"],
            ["Best CV F1", "75.64%", "Stable across validation folds"],
            ["Test F1 (class 1)", "75.85%", "Strongest performance for the majority class"],
            ["Test ROC-AUC", "68.90%", "Moderate ability to rank operating conditions"],
            ["Class 0 recall", "37.05%", "Many class 0 cases remain undetected"],
        ],
        [1.4, 1.2, 4.1],
    )

    doc.add_heading("2. Business Context and Problem Statement", level=1)
    doc.add_paragraph(
        "Vehicle and equipment operators need to reduce unplanned failures without "
        "performing unnecessary maintenance. Sensor readings such as engine speed, oil "
        "pressure, fuel pressure, coolant pressure, and temperature provide continuous "
        "signals about operating health. The business problem is to convert these signals "
        "into a repeatable classification that can prioritize inspections and maintenance."
    )
    doc.add_heading("2.1 Business Objective", level=2)
    add_bullets(
        doc,
        [
            "Classify whether an engine is in condition 0 or condition 1 from sensor data.",
            "Identify the measurements that most strongly separate the operating conditions.",
            "Create a reproducible training and evaluation process with experiment tracking.",
            "Publish the selected model and evidence so that reviewers and future users can validate it.",
            "Translate model findings into practical maintenance actions and deployment safeguards.",
        ],
    )
    doc.add_heading("2.2 Success Criteria", level=2)
    doc.add_paragraph(
        "Success requires more than a high accuracy value. The solution must maintain "
        "reasonable precision and recall, perform consistently across cross-validation "
        "folds, retain an untouched test set, expose class-level results, and provide "
        "traceable model artifacts."
    )

    doc.add_heading("3. Data Description and Governance", level=1)
    doc.add_paragraph(
        "The source contains 19,535 engine observations, six sensor variables, and one "
        "binary target. The data covers both larger and smaller engines; therefore, values "
        "should be interpreted as a mixed operating population rather than a single engine specification."
    )
    overview_rows = [
        ["Engine RPM", "Speed", "61.00", "746.00", "2,239.00"],
        ["Lubricating oil pressure", "Pressure", "0.00", "3.16", "7.27"],
        ["Fuel pressure", "Pressure", "0.00", "6.20", "21.14"],
        ["Coolant pressure", "Pressure", "0.00", "2.17", "7.48"],
        ["Lubricating oil temperature", "Temperature", "71.32", "76.82", "89.58"],
        ["Coolant temperature", "Temperature", "61.67", "78.35", "195.53"],
    ]
    add_table(
        doc,
        ["Variable", "Role", "Minimum", "Median", "Maximum"],
        overview_rows,
        [2.2, 1.1, 1.0, 1.0, 1.0],
    )
    doc.add_paragraph(
        "Quality checks found no missing values and no duplicate rows. All fields are "
        "numeric. Extreme values were retained because unusual sensor readings may carry "
        "the failure signal that predictive maintenance is intended to detect."
    )
    p = doc.add_paragraph()
    p.add_run("Public data endpoint: ").bold = True
    add_hyperlink(
        p,
        "Hugging Face engineered dataset",
        "https://huggingface.co/datasets/saranka85/predictive-maintenance-engineered-data",
    )

    doc.add_heading("4. Analytical Approach", level=1)
    add_numbered(
        doc,
        [
            "Register and reload the source data through Hugging Face to establish a reproducible data source.",
            "Validate schema, missing values, duplicates, target labels, and numerical ranges.",
            "Explore distributions, outliers, class balance, correlations, and class-level separation.",
            "Create deterministic engineering features from related pressure, temperature, and RPM measurements.",
            "Make a stratified 80:20 train/test split so both sets preserve the target distribution.",
            "Tune a Random Forest with five-fold stratified cross-validation using F1-score for selection.",
            "Track every parameter combination and evaluation artifact with MLflow.",
            "Evaluate the selected model once on the untouched test set and publish the model to Hugging Face.",
        ],
    )

    doc.add_heading("5. Exploratory Data Analysis", level=1)
    doc.add_heading("5.1 Target Distribution", level=2)
    doc.add_paragraph(
        "Condition 1 represents 12,317 records (63.05%), while condition 0 represents "
        "7,218 records (36.95%). This moderate imbalance can make overall accuracy look "
        "better than minority-class performance, so class-level precision, recall, and F1-score are required."
    )
    add_figure(doc, FIG_DIR / "target_distribution.png", "Figure 1. Distribution of engine condition classes", 4.8)

    doc.add_heading("5.2 Sensor Distributions and Outliers", level=2)
    doc.add_paragraph(
        "Most sensor variables are right-skewed and include high-end observations. "
        "Lubricating oil temperature has the largest IQR-based outlier share (13.40%), "
        "followed by fuel pressure (5.81%) and coolant pressure (4.02%). These records "
        "were not removed automatically because they can represent genuine operating stress."
    )
    add_figure(doc, FIG_DIR / "hist_engine_rpm.png", "Figure 2. Distribution of engine RPM", 5.4)
    add_figure(doc, FIG_DIR / "boxplot_fuel_pressure.png", "Figure 3. Fuel pressure and high-end observations", 5.4)

    doc.add_heading("5.3 Relationships with Engine Condition", level=2)
    doc.add_paragraph(
        "Engine RPM is the strongest individual separator. Condition 0 has a median of "
        "843 RPM versus 690 RPM for condition 1, with a moderate rank-biserial effect of "
        "-0.339. Fuel pressure is the second strongest separator, but its effect is small. "
        "All variables overlap across the two classes, confirming that no single threshold "
        "can reliably determine engine condition."
    )
    add_figure(
        doc,
        FIG_DIR / "feature_separation_effect_sizes.png",
        "Figure 4. Practical class-separation effect sizes by sensor",
        6.3,
    )
    add_figure(
        doc,
        FIG_DIR / "correlation_matrix.png",
        "Figure 5. Correlation matrix for sensor variables and target",
        5.8,
    )
    doc.add_paragraph(
        "Sensor-to-sensor correlations are weak, which reduces concern about linear "
        "multicollinearity. The limited target correlations and broad class overlap support "
        "the use of a nonlinear model that can combine several measurements."
    )

    doc.add_heading("6. Data Preparation and Feature Engineering", level=1)
    doc.add_paragraph(
        "Column names were standardized, fields were converted to numeric types, target "
        "labels were validated, and non-finite values were checked. No rows were removed. "
        "The data was then split using a fixed random seed and stratification."
    )
    add_table(
        doc,
        ["Dataset", "Rows", "Share", "Purpose"],
        [
            ["Training", "15,628", "80.00%", "Model fitting and cross-validation"],
            ["Test", "3,907", "20.00%", "Final independent evaluation"],
        ],
        [1.4, 1.1, 1.1, 3.3],
    )
    doc.add_heading("6.1 Engineered Features", level=2)
    add_table(
        doc,
        ["Feature", "Reason for inclusion"],
        [
            ["Temperature difference", "Captures imbalance between coolant and oil temperature"],
            ["Mean temperature", "Summarizes overall thermal operating state"],
            ["Mean pressure", "Summarizes the three pressure systems"],
            ["Pressure range", "Measures disagreement among pressure readings"],
            ["Oil pressure per 1,000 RPM", "Normalizes oil pressure for engine speed"],
            ["Fuel pressure per 1,000 RPM", "Normalizes fuel pressure for engine speed"],
            ["RPM × fuel pressure", "Represents a proxy for operating load"],
        ],
        [2.4, 4.5],
    )

    doc.add_heading("7. Model Building and Experiment Tracking", level=1)
    doc.add_heading("7.1 Model Choice", level=2)
    doc.add_paragraph(
        "Random Forest was selected because it handles nonlinear relationships, feature "
        "interactions, skewed variables, and outliers without requiring distributional "
        "assumptions. It also provides feature importance values and is less sensitive "
        "than a single decision tree to sampling variation."
    )
    doc.add_heading("7.2 Hyperparameter Tuning", level=2)
    add_table(
        doc,
        ["Parameter", "Values tested"],
        [
            ["Number of trees", "200, 400"],
            ["Maximum depth", "Unlimited, 16"],
            ["Minimum samples per leaf", "1, 3"],
            ["Maximum features", "Square root, 75%"],
            ["Class weighting", "None, balanced"],
        ],
        [2.4, 4.2],
    )
    doc.add_paragraph(
        "The grid contained 32 combinations. Five validation folds produced 160 model fits. "
        "F1-score was used to select the final configuration, while accuracy, precision, "
        "recall, and ROC-AUC were also recorded."
    )
    best = metadata["best_parameters"]
    add_table(
        doc,
        ["Selected parameter", "Value"],
        [
            ["Number of trees", best["n_estimators"]],
            ["Maximum depth", best["max_depth"]],
            ["Maximum features", best["max_features"]],
            ["Minimum samples per leaf", best["min_samples_leaf"]],
            ["Class weighting", "None"],
            ["Mean CV F1", f"{metadata['best_mean_cv_f1'] * 100:.2f}%"],
        ],
        [3.2, 2.4],
    )

    doc.add_heading("7.3 MLflow Experiment Tracking", level=2)
    doc.add_paragraph(
        "MLflow stored one parent run and 32 child runs. Every child run records its full "
        "parameter set, validation metrics, F1 variability, and rank. The parent run stores "
        "the selected parameters, final test metrics, model signature, input example, "
        "classification report, confusion matrix, tuning results, and serialized model."
    )
    add_table(
        doc,
        ["Tracking item", "Value"],
        [
            ["Experiment", "predictive-maintenance-random-forest"],
            ["Parent run ID", metadata["mlflow_parent_run_id"]],
            ["Reviewer tracking format", "CSV and JSON"],
            ["Tracked runs", "1 parent + 32 candidates"],
            ["Selection metric", "Mean cross-validation F1"],
        ],
        [2.0, 4.8],
    )
    doc.add_paragraph(
        "Reviewers do not need MLflow or a database client. A portable CSV/JSON export is "
        "included with the Hugging Face model so all parameters, metrics, tags, statuses, "
        "and run relationships can be inspected directly."
    )

    doc.add_heading("8. Model Performance", level=1)
    metrics = metadata["test_metrics"]
    add_table(
        doc,
        ["Metric", "Test result", "Interpretation"],
        [
            ["Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%", "Correct classifications overall"],
            ["Precision (class 1)", f"{metrics['test_precision'] * 100:.2f}%", "Reliability of class 1 alerts"],
            ["Recall (class 1)", f"{metrics['test_recall'] * 100:.2f}%", "Share of actual class 1 cases found"],
            ["F1 (class 1)", f"{metrics['test_f1'] * 100:.2f}%", "Balance of precision and recall"],
            ["ROC-AUC", f"{metrics['test_roc_auc'] * 100:.2f}%", "Moderate ranking ability"],
        ],
        [1.8, 1.3, 3.6],
    )
    add_figure(
        doc,
        FIG_DIR / "random_forest_confusion_matrix.png",
        "Figure 6. Confusion matrix on the held-out test set",
        5.0,
    )
    add_table(
        doc,
        ["Actual class", "Correct", "Incorrect", "Recall"],
        [
            ["Condition 0", int(cm[0, 0]), int(cm[0, 1]), f"{class_report.loc['0', 'recall'] * 100:.2f}%"],
            ["Condition 1", int(cm[1, 1]), int(cm[1, 0]), f"{class_report.loc['1', 'recall'] * 100:.2f}%"],
        ],
        [1.8, 1.2, 1.2, 1.2],
    )
    doc.add_paragraph(
        "The test F1-score of 75.85% is close to the mean cross-validation F1-score of "
        "75.64%, which indicates stable generalization rather than obvious overfitting. "
        "However, the model is much better at identifying condition 1 than condition 0. "
        "Only 37.05% of condition 0 cases are correctly identified."
    )
    add_figure(doc, importance_path, "Figure 7. Top Random Forest feature importances", 6.2)
    top_features = ", ".join(feature_importance.head(5)["Feature"].str.replace("_", " ").tolist())
    doc.add_paragraph(
        f"The model's five most influential inputs are {top_features}. Feature importance "
        "shows which variables the model uses most often, but it does not prove causation."
    )

    doc.add_heading("9. Business Insights", level=1)
    add_bullets(
        doc,
        [
            "Engine speed is the clearest individual operating signal, but it is not sufficient on its own.",
            "Fuel pressure adds useful separation and should be monitored jointly with RPM rather than through an isolated limit.",
            "Pressure and temperature interactions contribute information even when their individual correlations are weak.",
            "Extreme sensor values should trigger validation and inspection workflows rather than automatic deletion or automatic failure declarations.",
            "The model is currently biased toward the majority condition; headline accuracy therefore understates the operational risk of missed class 0 cases.",
            "Experiment tracking and public artifacts make the result auditable and allow future models to be compared against the same baseline.",
        ],
    )

    doc.add_heading("10. Actionable Recommendations", level=1)
    add_table(
        doc,
        ["Priority", "Recommendation", "Business value"],
        [
            [
                "Immediate",
                "Use the model as a risk-screening tool that prioritizes engines for review; do not automate maintenance decisions yet.",
                "Captures value while limiting safety and cost exposure.",
            ],
            [
                "Immediate",
                "Define the operational meaning and cost of condition 0 and condition 1 before selecting an alert threshold.",
                "Aligns model optimization with real failure economics.",
            ],
            [
                "Near term",
                "Tune the probability threshold and compare class-weighted or resampled models to improve condition 0 recall.",
                "Reduces missed cases in the weaker class.",
            ],
            [
                "Near term",
                "Benchmark Gradient Boosting, AdaBoost, and XGBoost using the same cross-validation and test protocol.",
                "May improve nonlinear separation and class balance.",
            ],
            [
                "Near term",
                "Validate the coolant-temperature maximum of 195.53 and establish sensor plausibility rules.",
                "Separates real overheating events from sensor faults.",
            ],
            [
                "Deployment",
                "Monitor class distribution, sensor drift, recall by class, and alert volume after release.",
                "Detects performance decay before it affects operations.",
            ],
        ],
        [0.9, 3.8, 2.3],
    )

    doc.add_heading("11. Limitations and Risk Controls", level=1)
    add_bullets(
        doc,
        [
            "The target labels do not describe the exact maintenance action, failure mode, or cost consequence.",
            "The data contains mixed engine populations; performance may vary by engine type, age, environment, or duty cycle.",
            "The model is evaluated on a random holdout, not a future time period or a separate fleet.",
            "ROC-AUC is moderate and condition 0 recall is low, so the model is not ready for autonomous decision-making.",
            "Feature importance is predictive, not causal; maintenance policies require engineering validation.",
            "A deployment should include confidence thresholds, manual review, audit logs, fallback rules, and periodic retraining.",
        ],
    )

    doc.add_heading("12. Conclusion", level=1)
    doc.add_paragraph(
        "The project demonstrates a complete and reproducible predictive-maintenance "
        "workflow: governed data access, quality validation, exploratory analysis, feature "
        "engineering, stratified tuning, MLflow tracking, independent evaluation, and "
        "Hugging Face model registration. The Random Forest establishes a credible baseline "
        "with stable F1 performance, but unequal class recall remains the main business risk. "
        "The next phase should focus on the cost of each error type, threshold optimization, "
        "boosting-model comparisons, and validation on future or fleet-specific data."
    )

    doc.add_page_break()
    doc.add_heading("Appendix A. Reproducibility and Public Artifacts", level=1)
    endpoints = [
        ("Engineered dataset", "https://huggingface.co/datasets/saranka85/predictive-maintenance-engineered-data"),
        ("Registered model repository", "https://huggingface.co/saranka85/predictive-maintenance-random-forest"),
        ("Model card", "https://huggingface.co/saranka85/predictive-maintenance-random-forest/blob/main/README.md"),
        ("Model metadata", "https://huggingface.co/saranka85/predictive-maintenance-random-forest/blob/main/model_metadata.json"),
        ("Experiment summary", "https://huggingface.co/saranka85/predictive-maintenance-random-forest/blob/main/experiment_summary.json"),
        ("MLflow run export", "https://huggingface.co/saranka85/predictive-maintenance-random-forest/blob/main/mlflow_runs.csv"),
        ("Complete tuning results", "https://huggingface.co/saranka85/predictive-maintenance-random-forest/blob/main/random_forest_cv_results.csv"),
        ("Classification report", "https://huggingface.co/saranka85/predictive-maintenance-random-forest/blob/main/classification_report.csv"),
        ("Confusion matrix", "https://huggingface.co/saranka85/predictive-maintenance-random-forest/blob/main/confusion_matrix.png"),
    ]
    for label, url in endpoints:
        p = doc.add_paragraph()
        p.add_run(f"{label}: ").bold = True
        add_hyperlink(p, url, url)

    doc.add_heading("Appendix B. Extended Model Results", level=1)
    top_cv = cv_results.sort_values("rank_test_f1").head(5)
    cv_rows = []
    for _, row in top_cv.iterrows():
        params = row["params"]
        cv_rows.append(
            [
                int(row["rank_test_f1"]),
                f"{row['mean_test_f1'] * 100:.2f}%",
                f"{row['std_test_f1'] * 100:.2f}%",
                f"{row['mean_test_roc_auc'] * 100:.2f}%",
                params,
            ]
        )
    add_table(
        doc,
        ["Rank", "Mean F1", "F1 std.", "Mean ROC-AUC", "Parameters"],
        cv_rows,
        [0.5, 0.8, 0.7, 1.0, 4.2],
    )
    class_rows = []
    for label in ["0", "1", "macro avg", "weighted avg"]:
        row = class_report.loc[label]
        class_rows.append(
            [
                label,
                f"{row['precision'] * 100:.2f}%",
                f"{row['recall'] * 100:.2f}%",
                f"{row['f1-score'] * 100:.2f}%",
                f"{int(row['support']):,}",
            ]
        )
    add_table(
        doc,
        ["Class / average", "Precision", "Recall", "F1-score", "Support"],
        class_rows,
        [1.6, 1.1, 1.1, 1.1, 1.0],
    )

    doc.add_heading("Appendix C. Reviewer Experiment Tracking", level=1)
    doc.add_paragraph(
        "The official reviewer evidence is the portable MLflow run export published with "
        "the model. It can be opened directly in Excel, Google Sheets, or any CSV reader."
    )
    p = doc.add_paragraph()
    add_hyperlink(
        p,
        "Open the MLflow run CSV on Hugging Face",
        "https://huggingface.co/saranka85/predictive-maintenance-random-forest/blob/main/mlflow_runs.csv",
    )
    doc.add_paragraph(
        "The CSV contains the parent run and all 32 tuning candidates, including parameters, "
        "cross-validation metrics, ranks, tags, statuses, and timestamps."
    )

    # Ensure footers exist on any sections created by Word.
    for section in doc.sections:
        add_page_number(section)

    doc.core_properties.title = "Predictive Maintenance for Engine Systems"
    doc.core_properties.subject = "Business report with EDA, modeling, MLflow tracking, and recommendations"
    doc.core_properties.author = "Saravanan K. A."
    doc.core_properties.keywords = "predictive maintenance, random forest, MLflow, Hugging Face"
    doc.save(REPORT_PATH)
    print(REPORT_PATH)
    print(f"Size: {REPORT_PATH.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
