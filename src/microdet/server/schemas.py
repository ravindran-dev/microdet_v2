from pydantic import BaseModel, ConfigDict, Field


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str = Field(max_length=40)
    values: dict[str, str] = Field(default_factory=dict, max_length=30)


class LoadModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=1000)
