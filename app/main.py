# Main FastAPI file for auto insurance pricing. Defines the application, the routes and the Swagger documentation.
# The data schemas (input contract and responses) live in schemas.py.

# Import required libraries
import inspect  # cleandoc removes the code indentation from the Swagger description

import uvicorn  # Library to run the ASGI server (Uvicorn)
from fastapi import FastAPI  # Core library to build the REST API

# Import inference functions and data schemas from local modules
from .inference import predict_amount, predict_frequency, predict_premium
from .schemas import AmountResponse, ContractInput, FrequencyResponse, HealthResponse, PremiumResponse

# 1. METADATA AND SWAGGER CONFIGURATION (OPENAPI)
tags_metadata = [
    {
        "name": "Monitoring",
        "description": "Server health check probes.",
    },
    {
        "name": "Pricing Engine",
        "description": "Machine Learning inference endpoints for pricing. "
        "All three routes take **one contract** (JSON) and return JSON numbers.",
    },
]

app = FastAPI(
    title="Auto Insurance Pricing API - M2 Fintech",
    # Without cleandoc, the 4-space indentation makes Markdown render the text as a code block
    description=inspect.cleandoc("""
    **Production-ready REST API** for auto insurance contract pricing.

    ### Modeling:
    * **Frequency**: Optimal blending (Logistic Regression + XGBClassifier)
    * **Severity**: Optimal blending (Log-transformed Ridge + XGBRegressor Gamma) on the 99th percentile
    * **Pure Premium**: Strict application of the `Frequency * Amount` formula

    ### Input rules (summary, see the `ContractInput` schema below for every field):
    * Categorical fields only accept the values seen in training (e.g. `sex_conducteur1` = `"M"` or `"F"`).
    * Numbers must be JSON numbers: `"30"` (string) or `true` are refused for a numeric field.
    * **No second driver** (`conducteur2 = "No"`): `age_conducteur2 = 0`, `anciennete_permis2 = 0`
      and `sex_conducteur2 = null`.
    * **Second driver** (`conducteur2 = "Yes"`): `age_conducteur2` >= 18 and `sex_conducteur2` = `"M"` or `"F"`.
    * `anciennete_permis1/2 = 111` means *unknown* (data source convention), `poids_vehicule = 0`
      and `cylindre_vehicule = 0` mean *not provided*.
    * Only `sex_conducteur2` and `anciennete_vehicule` may be `null`.

    ### Errors:
    Any invalid input (missing field, wrong type, unknown category, out-of-range value,
    inconsistent second driver, empty body) returns **HTTP 422**, never 500.
    """),
    version="1.2.0",
    openapi_tags=tags_metadata,
    swagger_ui_parameters={"syntaxHighlight.theme": "monokai"},
)

# 2. API ROUTES DEFINITION


@app.get("/health", tags=["Monitoring"], summary="Check API health", response_model=HealthResponse)
def health_check():
    """
    Liveness probe. Returns a 200 status code and status 'ok' if the server
    is operational and ready to accept connections.
    """
    return {"status": "ok"}


@app.post(
    "/predict_frequency",
    tags=["Pricing Engine"],
    summary="Predict claim frequency",
    response_model=FrequencyResponse,
)
def route_predict_frequency(contract: ContractInput):
    """
    Calculates claim occurrence probability for a given contract
    via blending (LogReg + XGBClassifier).
    Returns a float between 0 and 1.
    """
    # .model_dump() converts validated Pydantic payload into a Python dictionary
    freq = predict_frequency(contract.model_dump())
    return {"frequency": max(0.0, float(freq))}


@app.post("/predict_amount", tags=["Pricing Engine"], summary="Predict claim severity", response_model=AmountResponse)
def route_predict_amount(contract: ContractInput):
    """
    Estimates claim cost if it occurs via blending
    (Log Ridge with Duan correction + XGBRegressor Gamma).
    Returns a non-negative float.
    """
    amount = predict_amount(contract.model_dump())
    return {"amount": max(0.0, float(amount))}


@app.post("/predict", tags=["Pricing Engine"], summary="Calculate total pure premium", response_model=PremiumResponse)
def route_predict(contract: ContractInput):
    """
    Aggregates frequency and severity to return total pure premium
    following strict coursework actuarial rule: premium = frequency * amount.
    """
    payload = contract.model_dump()

    # Call local inference module
    result = predict_premium(payload)

    return {
        "frequency": max(0.0, float(result["frequency"])),
        "amount": max(0.0, float(result["amount"])),
        "premium": max(0.0, float(result["premium"])),
    }


# ENTRY POINT FOR DIRECT EXECUTION
if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
