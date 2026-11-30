import base64
from typing import TypedDict, cast, Literal

from audioml.shared.data import AmpSetting


class DataURL(TypedDict):
    media_type: str | None
    data: bytes


class IndexPostRequest[D: str | DataURL](TypedDict):
    setting: AmpSetting
    dataUrl: D

class IndexResponse[D: str | DataURL](TypedDict):
    setting: AmpSetting
    original: D
    groundTruth: D
    prediction: D

def parse_index_request(r: IndexPostRequest[str]) -> IndexPostRequest[DataURL]:
    n = cast(IndexPostRequest[DataURL], r)
    n["dataUrl"] = parse_data_url(r["dataUrl"])
    return n


def convert_index_response(r: IndexResponse[DataURL]) -> IndexResponse[str]:
    n = cast(IndexResponse[str], r)
    n["original"] = dataurl_to_str(r["original"])
    n["groundTruth"] = dataurl_to_str(r["groundTruth"])
    n["prediction"] = dataurl_to_str(r["prediction"])
    return n

class ABTestRequest(TypedDict):
    username: str
    page: int

class GetABTestingRespond[D: str | DataURL](TypedDict):
    groundTruth: D
    a: D
    b: D
    selected: Literal["a", "b", "n"] | None

class UpdateABTestingRequest[D: str | DataURL](ABTestRequest):
    selected: Literal["a", "b", "n"]

def convert_get_ab_testing_response(r: GetABTestingRespond[DataURL]) -> GetABTestingRespond[str]:
    n = cast(GetABTestingRespond[str], r)
    n["groundTruth"] = dataurl_to_str(r["groundTruth"])
    n["a"] = dataurl_to_str(r["a"])
    n["b"] = dataurl_to_str(r["b"])
    return n


def parse_data_url(s: str) -> DataURL:
    s = s.split(":")[1]
    optional, data = s.split(",")
    try:
        media_type, b64 = optional.split(";")
    except ValueError:
        media_type = None
        b64 = None

    if b64 == "base64":
        data = base64.b64decode(data)
    else:
        raise Exception(f"Invalid data url, expected base64: {data}")

    return DataURL(media_type=media_type, data=data)


def dataurl_to_str(s: DataURL) -> str:
    return f"data:{s["media_type"]};base64,{base64.b64encode(s["data"]).decode("ascii")}"
