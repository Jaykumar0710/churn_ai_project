import numpy as np

def prepare_input(data, cols):
    d = dict.fromkeys(cols, 0)

    d["tenure"] = data["tenure"]
    d["MonthlyCharges"] = data["MonthlyCharges"]

    if data["Contract"] == "One year":
        d["Contract_One year"] = 1
    elif data["Contract"] == "Two year":
        d["Contract_Two year"] = 1

    if data["InternetService"] == "Fiber optic":
        d["InternetService_Fiber optic"] = 1

    if data["PaperlessBilling"] == "Yes":
        d["PaperlessBilling_Yes"] = 1

    return np.array([list(d.values())])