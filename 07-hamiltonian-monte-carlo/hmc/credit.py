"""The German credit data (Hofmann, 1994, UCI Statlog), as a Bayesian logistic regression.

1,000 loan applicants, each with 7 numeric and 13 categorical attributes, labelled good or bad credit
risk. It is the 25-parameter benchmark Hoffman and Gelman used for NUTS; this version keeps the categories
readable by coding each as indicators against a reference level, which gives 48 coefficients.

Following Gelman et al. (2008), numeric inputs are centred and scaled to standard deviation ½, so a
coefficient on a numeric input is comparable to one on a 0/1 indicator. Every slope gets a Cauchy-like
weakly informative N(0, 2.5²) prior, and the intercept N(0, 10²).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .targets import Target, logistic_regression

DATA = Path(__file__).resolve().parent.parent / "data" / "german.data"

NUMERIC = {
    1: "Loan duration (months)",
    4: "Loan amount (log DM)",
    7: "Instalment, % of income",
    10: "Years at current address",
    12: "Age",
    15: "Existing loans at this bank",
    17: "People supported",
}

# For each categorical column: the reference level (dropped), then the levels coded as indicators.
CATEGORIES = {
    0: ("Checking account", "A11", {"A12": "0–200 DM", "A13": "200 DM or more", "A14": "none"}),
    2: ("Credit history", "A32", {"A30": "no loans taken", "A31": "all paid at this bank", "A33": "past delays",
                                   "A34": "critical, loans elsewhere"}),
    3: ("Purpose", "A43", {"A40": "new car", "A41": "used car", "A42": "furniture", "A44": "appliances",
                           "A45": "repairs", "A46": "education", "A48": "retraining", "A49": "business",
                           "A410": "other"}),
    5: ("Savings", "A61", {"A62": "100–500 DM", "A63": "500–1000 DM", "A64": "1000 DM or more",
                           "A65": "none known"}),
    6: ("Employed for", "A73", {"A71": "unemployed", "A72": "under 1 year", "A74": "4–7 years",
                                "A75": "7 years or more"}),
    8: ("Status", "A93", {"A91": "male, divorced", "A92": "female, not single", "A94": "male, married"}),
    9: ("Other debtors", "A101", {"A102": "co-applicant", "A103": "guarantor"}),
    11: ("Property", "A121", {"A122": "savings agreement", "A123": "car or other", "A124": "none known"}),
    13: ("Other instalment plans", "A143", {"A141": "bank", "A142": "stores"}),
    14: ("Housing", "A152", {"A151": "rents", "A153": "for free"}),
    16: ("Job", "A173", {"A171": "unskilled, non-resident", "A172": "unskilled, resident",
                         "A174": "management or self-employed"}),
    18: ("Telephone", "A191", {"A192": "registered"}),
    19: ("Foreign worker", "A201", {"A202": "no"}),
}


def load(path: Path = DATA) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Design matrix (with an intercept column first), labels (1 = bad credit risk) and column names."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    cols, names = [np.ones(len(rows))], ["Intercept"]
    for j, name in NUMERIC.items():
        x = np.array([float(r[j]) for r in rows])
        if j == 4:
            x = np.log(x)
        cols.append((x - x.mean()) / (2 * x.std()))
        names.append(name)
    for j, (group, _reference, levels) in CATEGORIES.items():
        for code, label in levels.items():
            cols.append(np.array([r[j] == code for r in rows], float))
            names.append(f"{group}: {label}")
    y = np.array([r[20] == "2" for r in rows], float)
    return np.column_stack(cols), y, names


def target(gradient: str = "autodiff", path: Path = DATA) -> Target:
    X, y, names = load(path)
    prior = np.full(X.shape[1], 2.5)
    prior[0] = 10.0
    return logistic_regression(X, y, prior, names, gradient, "German credit, logistic regression")
