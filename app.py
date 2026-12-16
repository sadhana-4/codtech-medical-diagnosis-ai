"""Medical Diagnosis AI: local educational demo, not a clinical tool."""
import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SOURCE = "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic"
HOST = "127.0.0.1"


class Benchmark:
    """Train on one partition and display only examples from the other."""
    labels = ("Benign", "Malignant")

    def __init__(self):
        self.data = load_breast_cancer()
        # sklearn encodes malignant as 0; convert it to the positive class.
        self.y = (self.data.target == 0).astype(int)
        self.train, self.test = train_test_split(
            np.arange(len(self.y)), test_size=0.25, random_state=42,
            stratify=self.y,
        )
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        self.model.fit(self.data.data[self.train], self.y[self.train])
        x_test = self.data.data[self.test]
        y_test = self.y[self.test]
        self.scores = self.model.predict_proba(x_test)[:, 1]
        self.pred = (self.scores >= 0.5).astype(int)
        self.tn, self.fp, self.fn, self.tp = confusion_matrix(y_test, self.pred, labels=[0, 1]).ravel()
        self.accuracy = accuracy_score(y_test, self.pred)
        self.recall = self.tp / (self.tp + self.fn)
        self.specificity = self.tn / (self.tn + self.fp)
        self.auc = roc_auc_score(y_test, self.scores)
        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(self.data.data[self.train], self.y[self.train])
        self.baseline = baseline.score(x_test, y_test)
        self.missed = np.flatnonzero((y_test == 1) & (self.pred == 0))

    def example(self, index):
        if not 0 <= index < len(self.test):
            raise ValueError("Select an existing held-out example.")
        row = self.test[index]
        return self.labels[self.y[row]], self.labels[self.pred[index]], self.scores[index]

    def summary(self):
        return (
            f"Wisconsin benchmark | train: {len(self.train)} | holdout: {len(self.test)}\n"
            f"Accuracy {self.accuracy:.1%}; malignant recall {self.recall:.1%}; "
            f"specificity {self.specificity:.1%}; ROC-AUC {self.auc:.3f}\n"
            f"Majority-class baseline accuracy {self.baseline:.1%}\n"
            f"TN={self.tn} FP={self.fp} FN={self.fn} TP={self.tp}"
        )


STYLE = """
:root{color-scheme:dark;--fg:#e9f2f7;--muted:#afc5d3;--teal:#71e2cd;--amber:#ffc582;--edge:#30475a}
*{box-sizing:border-box} body{margin:0;padding:34px 18px 52px;background:#0c1825;color:var(--fg);
font:16px/1.55 system-ui,sans-serif} main{max-width:1000px;margin:auto} p{margin:.45rem 0} 
header,.card{border:1px solid var(--edge);border-radius:16px;padding:22px;background:#122437} 
header{background:linear-gradient(120deg,#142b45,#183e46);margin-bottom:18px}
h1{font-size:clamp(2rem,6vw,3.5rem);line-height:1.05;margin:.2em 0} h2{margin:0 0 10px;font-size:1.25rem}
h3{margin:1rem 0 .3rem} a{color:var(--teal)} .eyebrow{color:var(--teal);font-size:.8rem;letter-spacing:.13em;font-weight:750}
.muted{color:var(--muted)} .warning{margin-top:14px;border-left:3px solid var(--amber);padding:8px 13px;
background:#251f22;color:#ffe0b7}
.grid{display:grid;grid-template-columns:1.12fr 1fr;gap:16px;align-items:start}
.metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-bottom:12px}
.metric{border:1px solid var(--edge);border-radius:10px;padding:8px 12px;color:var(--muted)}
.metric strong{display:block;font-size:1.4rem;color:var(--fg)}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:12px 0} 
th,td{border:1px solid var(--edge);padding:8px;text-align:left} td.miss{color:var(--amber);font-weight:750}
.formrow{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 12px} select,button{font:inherit;border-radius:7px;padding:7px 10px;
border:1px solid var(--edge);background:#19324b;color:var(--fg);max-width:100%}
button{background:var(--teal);color:#092631;font-weight:700;cursor:pointer} 
.result{border:1px solid var(--edge);background:#102031;padding:10px 12px;border-radius:9px}
footer{margin-top:18px}.skip{position:absolute;left:-999px}.skip:focus{left:1em;top:1em} 
@media(max-width:720px){.grid{grid-template-columns:1fr}} 
"""


def page(model, selected=0, problem=""):
    actual, predicted, score = model.example(selected)
    options = "".join(
        f'<option value="{i}"{" selected" if selected == i else ""}>Holdout example {i + 1:03d}</option>'
        for i in range(len(model.test))
    )
    stats = (
        ("Accuracy", f"{model.accuracy:.1%}"),
        ("Malignant recall", f"{model.recall:.1%}"),
        ("Specificity", f"{model.specificity:.1%}"),
        ("ROC-AUC", f"{model.auc:.3f}"),
    )
    metrics = "".join(f'<div class="metric">{name}<strong>{value}</strong></div>' for name, value in stats)
    missed_link = (
        f'<p><a href="/?example={int(model.missed[0])}">Open a false-negative example</a></p>'
        if len(model.missed) else "<p>No false negatives on this holdout; other datasets may differ.</p>"
    )
    error = f'<p class="warning" role="alert">{escape(problem)}</p>' if problem else ""
    outcome = "Matched dataset label" if actual == predicted else "Did not match dataset label"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Medical Diagnosis AI | CodTech</title><style>{STYLE}</style></head>
<body><a href="#benchmark" class="skip">Skip to benchmark</a><main>
<header><p class="eyebrow">CODTECH DATA SCIENCE &middot; TASK 04</p>
<h1>Medical Diagnosis AI</h1><p>Wisconsin breast cancer classification benchmark</p>
<p class="warning"><strong>Education only. Not for diagnosis or clinical decisions.</strong> This local app uses
fixed historical dataset records, has no patient-data input, and cannot assess anyone's health.</p></header>
<div class="grid" id="benchmark">
<section class="card" aria-labelledby="evaluation"><h2 id="evaluation">Holdout evaluation</h2><div class="metrics">{metrics}</div>
<p class="muted">Majority-class baseline accuracy: {model.baseline:.1%}</p>
<table><caption>Confusion matrix at score threshold 0.50</caption>
<thead><tr><th scope="col">Actual dataset label</th><th scope="col">Predicted benign</th><th scope="col">Predicted malignant</th></tr></thead>
<tbody><tr><th scope="row">Benign</th><td>{model.tn} TN</td><td>{model.fp} FP</td></tr>
<tr><th scope="row">Malignant</th><td class="miss">{model.fn} FN</td><td>{model.tp} TP</td></tr></tbody></table>
<p class="muted">A false negative here is a record labeled malignant that the model classified as benign.</p></section>
<section class="card" aria-labelledby="explore"><h2 id="explore">Explore a held-out record</h2>
<p class="muted">The example numbers are local display IDs, not source record IDs.</p>{error}
<form action="/" method="get"><label for="example">Dataset example</label>
<div class="formrow"><select name="example" id="example">{options}</select><button type="submit">Show example</button></div></form>
<div class="result"><strong>{outcome}</strong><p>Dataset label: <b>{actual}</b><br>Model label: <b>{predicted}</b></p>
<p>Model score for malignant class: <b>{score:.3f}</b></p>
<p class="muted">This score is not an individual's chance of cancer. Calibration and clinical performance were not validated.</p></div>
{missed_link}<h3>Method</h3><p class="muted">Stratified 75/25 split: {len(model.train)} train, {len(model.test)} held out.
Standardization and logistic regression were fit only on training rows.</p></section>
</div><footer class="card"><strong>Data and scope</strong><p class="muted">
<a href="{SOURCE}">UCI Wisconsin Diagnostic Breast Cancer dataset</a>, distributed with scikit-learn:
569 historical records and 30 numeric features from digitized fine-needle aspirate images. No external validation or clinical review.</p></footer>
</main></body></html>"""


def make_server(model, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlsplit(self.path)
            if request.path != "/":
                self.send_error(404)
                return
            status, index, problem = 200, 0, ""
            try:
                values = parse_qs(request.query, max_num_fields=3, keep_blank_values=True).get("example", ["0"])
                if len(values) != 1 or len(values[0]) > 5 or not values[0].isascii() or not values[0].isdecimal():
                    raise ValueError
                index = int(values[0])
                model.example(index)
            except ValueError:
                status, index, problem = 400, 0, "Select one of the listed holdout examples."
            content = page(model, index, problem).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

    return ThreadingHTTPServer((HOST, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="Print benchmark results and exit.")
    parser.add_argument("--port", type=int, default=8074)
    args = parser.parse_args()
    model = Benchmark()
    print(model.summary())
    if not args.summary:
        with make_server(model, args.port) as server:
            print(f"Open http://{HOST}:{server.server_address[1]}/ in your browser. Press Ctrl+C to stop.", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
