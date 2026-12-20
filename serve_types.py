"""Validated byte image shared by both camera exercises."""
from typing import Annotated
from pydantic import BaseModel, Field
from aisle import SIZE

Pixel = Annotated[int, Field(strict=True, ge=0, le=255)]


class Frame(BaseModel):
    id: int
    pixels: list[Pixel] = Field(min_length=SIZE**2, max_length=SIZE**2)


