import glob
import random
from typing import cast

from pathlib import Path
from audioml.server.data import GetABTestingRespond, convert_get_ab_testing_response, ABTestRequest, SetABTestingRequest
from audioml.shared.misc import normalise_volume
import io
import flask
import librosa
from flask import Flask, request
import soundfile
from pedalboard_native.io import AudioFile
import numpy as np
import pickle
import pandas as pd

from .data import DataURL, IndexPostRequest, parse_index_request, convert_index_response, IndexResponse
from ..shared.misc import to_tensor
from ..shared.data import SharedCollection, AmpSetting
from ..shared.features import calculate_classical_features

with open("dump/classical.pickel", "rb") as f:
    classical: SharedCollection = pickle.load(f)

audioPath = Path("data/raw/")
all_files = glob.glob(str(audioPath / "**" / "*.wav"))

pickedData = Path("dump/abTest.pickel")

if pickedData.exists():
    with open(pickedData, "rb") as f:
        data = pickle.load(f)
else:
    data = pd.DataFrame(columns=["user", "page", "file", "selection", "a", "b", "ground_truth", "pred_is_a"])


def generate_data(user: str):
    global data
    d = []
    for i in range(50):
        file = random.choice(all_files)

        ground_truth_settings = AmpSetting(gain=random.random(), low=random.random(), mid=random.random(),
                                           treble=random.random())

        x, sr = librosa.load(file)

        ground_truth_x = process_audio(ground_truth_settings, x, sr)

        result = classical.model(
            to_tensor(classical.scaler.transform(calculate_classical_features(ground_truth_x, sr).to_numpy().reshape(1, -1))))[0]
        pred = AmpSetting(gain=result[0].item(), low=result[1].item(), mid=result[2].item(), treble=result[3].item())

        random_setting = AmpSetting(gain=random.random(), low=random.random(), mid=random.random(),
                                    treble=random.random())

        pred_is_a = random.choice([True, False])
        d.append({"user": user, "page": i, "file": file, "selection": None,
                  "a": pred if pred_is_a else random_setting,
                  "b": random_setting if pred_is_a else pred, "ground_truth": ground_truth_settings,
                  "pred_is_a": pred_is_a})

    df2 = pd.DataFrame(d)
    data = pd.concat([data, df2])


try:
    from .processing import process_audio
except ImportError as e:
    print(e)

    print("\033[31mERROR: Failed to import VST processing, effects will not be applied\033[0m")


    def process_audio(setting: AmpSetting, x: np.ndarray, sr: int) -> np.ndarray:
        return x


def create_app(test_config=None):
    app = Flask(__name__, instance_relative_config=True)

    app.secret_key = "4"

    @app.route('/')
    def index():
        return flask.send_file("../../web/index.html")

    @app.route('/ab-testing')
    def ab_testing():
        return flask.send_file("../../web/ab-testing.html")

    @app.route('/<path:path>')
    def serve(path):
        return flask.send_from_directory("../../web/", path)

    @app.route('/api/applyVst', methods=['POST'])
    def applyVst():
        body: IndexPostRequest[DataURL] = parse_index_request(request.get_json())

        # Pedalboard can load mp3
        with AudioFile(io.BytesIO(body["dataUrl"]["data"])) as f:
            x_stereo = f.read(f.frames)
            original_sr = f.samplerate

        x_mono = librosa.to_mono(x_stereo)
        sr = 22050
        x = librosa.resample(x_mono, orig_sr=original_sr, target_sr=sr)  # librosa default sample rate

        normalised_x = normalise_volume(x)

        original = io.BytesIO()
        soundfile.write(original, normalised_x, sr, format="ogg")

        ground_truth_x = process_audio(body["setting"], normalised_x, sr)

        ground_truth = io.BytesIO()
        soundfile.write(ground_truth, normalise_volume(ground_truth_x), sr, format="ogg")

        result = classical.model(
            to_tensor(classical.scaler.transform(calculate_classical_features(x, sr).to_numpy().reshape(1, -1))))[0]
        pred = AmpSetting(gain=result[0].item(), low=result[1].item(), mid=result[2].item(), treble=result[3].item())

        predicted_x = process_audio(pred, normalised_x, sr)

        print(predicted_x)

        predicted = io.BytesIO()
        soundfile.write(predicted, normalise_volume(predicted_x), sr, format="ogg")

        response = IndexResponse(original=DataURL(data=original.getvalue(), media_type="audio/ogg"),
                                 groundTruth=DataURL(data=ground_truth.getvalue(), media_type="audio/ogg"),
                                 prediction=DataURL(data=predicted.getvalue(), media_type="audio/ogg"), setting=pred)

        return convert_index_response(response)

    @app.route('/api/getAB', methods=['POST'])
    def getAB():
        body: ABTestRequest = cast(ABTestRequest, request.get_json())

        if len(data[data["user"] == body["username"]]) == 0:
            generate_data(body["username"])

        row = data[(data["user"] == body["username"]) & (data["page"] == body["page"])].iloc[0]

        x, sr = librosa.load(row["file"])

        ground_truth = process_audio(row["ground_truth"], x, sr)
        a = process_audio(row["a"], x, sr)
        b = process_audio(row["b"], x, sr)

        ground_truth_file = io.BytesIO()
        soundfile.write(ground_truth_file, normalise_volume(ground_truth), sr, format="ogg")

        a_file = io.BytesIO()
        soundfile.write(a_file, normalise_volume(a), sr, format="ogg")

        b_file = io.BytesIO()
        soundfile.write(b_file, normalise_volume(b), sr, format="ogg")

        return convert_get_ab_testing_response(
            GetABTestingRespond(groundTruth=DataURL(data=ground_truth_file.getvalue(), media_type="audio/ogg"),
                                a=DataURL(data=a_file.getvalue(), media_type="audio/ogg"),
                                b=DataURL(data=b_file.getvalue(), media_type="audio/ogg"),
                                selected=row["selection"]))

    @app.route('/api/setAB', methods=['POST'])
    def setAB():
        body: SetABTestingRequest = cast(SetABTestingRequest, request.get_json())

        if len(data[data["user"] == body["username"]]) == 0:
            generate_data(body["username"])

        data.loc[data.index[(data["user"] == body["username"]) & (data["page"] == body["page"])][0], "selection"] = body["selected"]

        with open(pickedData, "wb") as f:
            pickle.dump(data, f)

        return "meow"

    return app
