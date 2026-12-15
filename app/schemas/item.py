from pydantic import BaseModel, ConfigDict


class ItemBase(BaseModel):
    title: str
    description: str | None = None
    category: str | None = None


class ItemCreate(ItemBase):
    # items.id is a String primary key with no server default.
    id: str


class Item(ItemBase):
    id: str

    model_config = ConfigDict(from_attributes=True)
