from pydantic import BaseModel, Field


class PoseLandmarkPoint(BaseModel):
    name: str
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    visibility: float = Field(ge=0.0, le=1.0)
