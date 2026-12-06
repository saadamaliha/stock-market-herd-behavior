import numpy as np
import pandas as pd

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from typing import Literal, Optional

from simulation.dynamic_simulator import simulate_dynamic_market
from simulation.metrics import calculate_dynamic_metrics


# initializing the backend
app = FastAPI(
    title="Information Cascades in Markets"
)


# allowing requests from the dashboard during local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# defining and validating simulation parameters
class SimulationRequest(BaseModel):

    n: int = Field(default=100, ge=1, le=500)

    strategy: Literal[
        "bayesian",
        "independent",
        "herd"
    ] = "bayesian"

    p: float = Field(default=0.7, ge=0.5, le=0.99)

    alpha: float = Field(default=0.5, ge=0, le=1)

    informed_accuracy: float = Field(
        default=0.9,
        ge=0.5,
        le=0.99
    )

    informed_proportion: float = Field(
        default=0,
        ge=0,
        le=1
    )

    price_impact: float = Field(
        default=0.005,
        ge=0,
        le=0.02
    )

    threshold: float = Field(
        default=0.02,
        ge=0,
        le=0.05
    )

    initial_price: float = Field(
        default=100,
        gt=0
    )

    fundamental_value: Optional[
        Literal[80, 120]
    ] = None

    seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=4294967295
    )

    @model_validator(mode="after")
    def validate_accuracy(self):

        if (
            self.informed_proportion > 0
            and self.informed_accuracy <= self.p
        ):
            raise ValueError(
                "Informed accuracy must exceed regular accuracy."
            )

        return self


# converting numpy and pandas values to JSON-compatible values
def clean_json(value):

    if isinstance(value, dict):
        return {
            key: clean_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, np.ndarray)):
        return [
            clean_json(item)
            for item in value
        ]

    if isinstance(value, np.generic):
        return clean_json(value.item())

    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, float):
        if not np.isfinite(value):
            return None

    return value


# checking whether the backend is running
@app.get("/")
def home():

    return {
        "status": "running"
    }


# running the original python simulation
@app.post("/api/simulate")
def run_simulation(request: SimulationRequest):

    parameters = request.model_dump()

    # generating a seed for reproducibility
    if parameters["seed"] is None:

        parameters["seed"] = int(
            np.random.default_rng().integers(0, 2**32)
        )

    # generating investor-level results
    data = simulate_dynamic_market(
        **parameters
    )

    # calculating aggregate market metrics
    metrics = calculate_dynamic_metrics(data)

    # returning simulation results to the dashboard
    return clean_json({
        "parameters": parameters,
        "metrics": metrics,
        "investors": data.to_dict(orient="records")
    })