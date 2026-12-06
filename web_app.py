import base64
import re
import shutil
import uuid
from datetime import datetime
from math import atan2, degrees, isfinite
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from kyc.face_match import compare_faces, load_face_recognizer
from kyc.faces import detect_faces, load_face_detector
from kyc.id_ocr import extract_id_text

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
STATIC_DIR = PROJECT_DIR / "static"
TEMP_DIR = PROJECT_DIR / "temp_uploads"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"

app = FastAPI(title="VeriTrust | Identity Verification Platform")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

detector = load_face_detector(YUNET_PATH)
recognizer = load_face_recognizer(SFACE_PATH)

try:
    from kyc.id_ocr import get_ocr_engine
    get_ocr_engine()
except Exception:
    pass

_IMAGE_LANDMARKER = None


def get_image_landmarker():
    global _IMAGE_LANDMARKER
    if _IMAGE_LANDMARKER is None:
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            output_facial_transformation_matrixes=True,
            num_faces=2,
        )
        _IMAGE_LANDMARKER = vision.FaceLandmarker.create_from_options(options)
    return _IMAGE_LANDMARKER


REVIEW_QUEUE: list[dict] = []
DIGIT_MAP = str.maketrans("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669", "0123456789")

ID_OCR_CORRECTIONS = {
    "طاليم": "طالب",
    "الحسبات": "الحاسبات",
    "الاصطداعي": "الاصطناعي",
    "النشى": "أنثى",
    "انثى": "أنثى",
    "حطنى": "حتى",
    "حطي": "حتى",
    "الفاهرة": "القاهرة",
    "الفاذرة": "القاهرة",
    "القاهر": "القاهرة",
    "القاهرةة": "القاهرة",
    "تحفيق": "تحقيق",
    "الشحصية": "الشخصية",
    "القومى": "القومي",
    "بلطورية مصر العبية": "جمهورية مصر العربية",
}


def normalize_digits(text: str) -> str:
    return text.translate(DIGIT_MAP)


def is_decorative_or_noise(text: str, conf: float) -> bool:
    """Filter out barcode fragments, eagle emblem artifacts, and microprint noise."""
    stripped = text.strip()
    if len(stripped) <= 3:
        return True
    # Low-confidence non-field artifacts (emblem/stamp/barcode)
    if conf < 0.60 and not any(k in stripped for k in ("200", "202", "203", "30", "29", "بطاقة", "سارية")):
        return True
    return False


def clean_egyptian_id_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    for wrong, right in ID_OCR_CORRECTIONS.items():
        cleaned = cleaned.replace(wrong, right)

    norm = normalize_digits(cleaned)
    # Fix 9-digit expiry artifact where '/' was read as '1' (e.g., 203309108 -> 2033/09/08)
    norm = re.sub(
        r"(?<!\d)(20\d{2})(0[1-9]|1[0-2])[17](0[1-9]|[12]\d|3[01])(?!\d)",
        r"\1/\2/\3",
        norm,
    )
    # Format clean 8-digit dates (e.g., 20330908 -> 2033/09/08)
    norm = re.sub(
        r"(?<!\d)(19\d{2}|20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)",
        r"\1/\2/\3",
        norm,
    )
    return norm


def preprocess_id_for_ocr(image: np.ndarray, out_path: Path) -> Path:
    h, w = image.shape[:2]
    if w < 1400:
        scale = 1400.0 / max(w, 1)
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    # Gentle sharpening so '/' is preserved without turning into '1'
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
    sharpened = cv2.addWeighted(enhanced, 1.15, blurred, -0.15, 0)

    cv2.imwrite(str(out_path), sharpened)
    return out_path


def decode_base64_image(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image payload.")
    return img


def crop_face_to_base64(image: np.ndarray, face_box) -> str:
    h_img, w_img = image.shape[:2]
    x, y, w, h = [int(v) for v in face_box[:4]]
    pad_x = int(w * 0.18)
    pad_y = int(h * 0.22)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        crop = image
    _, buffer = cv2.imencode(".jpg", crop)
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


def measure_frame_pose(image: np.ndarray) -> dict:
    faces = detect_faces(detector, image)
    if len(faces) == 0:
        return {"face_count": 0, "yaw": None}
    if len(faces) > 1:
        return {"face_count": len(faces), "yaw": None}

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    landmarker = get_image_landmarker()
    result = landmarker.detect(mp_img)
    matrices = result.facial_transformation_matrixes
    if not matrices:
        return {"face_count": 1, "yaw": 0.0}

    rot = matrices[0]
    yaw = round(degrees(atan2(rot[0, 2], rot[2, 2])), 1)
    return {"face_count": 1, "yaw": yaw}


def validate_ocr_and_consistency(tagged_lines: list[tuple[str, str, float]]) -> tuple[dict, dict]:
    errors = []
    warnings = []
    parsed_lines = []
    valid_confs = []
    invalid_tokens = ("NOTVAL", "INVALID", "NULL", "NONE", "ERROR", "N/A", "???")
    extracted_dates: list[datetime] = []

    sep_date_pattern = re.compile(r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{4})\b")

    for side, raw_text, conf in tagged_lines:
        if is_decorative_or_noise(raw_text, conf):
            continue

        status = "valid"
        text = clean_egyptian_id_text(raw_text)
        norm_text = normalize_digits(text)
        upper_text = norm_text.upper()
        valid_confs.append(conf)

        if any(tok in upper_text for tok in invalid_tokens):
            status = "error"
            errors.append(f"[{side}] Corrupted or placeholder token detected: '{text}'")
        elif conf < 0.65:
            status = "warning"
            warnings.append(f"[{side}] Low OCR confidence ({conf * 100:.0f}%) on field: '{text}'")

        for match in sep_date_pattern.findall(norm_text):
            parts = re.split(r"[/-]", match)
            parsed_dt = None
            for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
                try:
                    parsed_dt = datetime.strptime("-".join(parts), fmt)
                    break
                except ValueError:
                    continue
            if parsed_dt is None:
                status = "error"
                errors.append(f"[{side}] Invalid calendar date format: '{match}'")
            else:
                extracted_dates.append(parsed_dt)

        parsed_lines.append({
            "side": side,
            "text": text,
            "confidence": round(conf * 100, 1),
            "status": status,
        })

    if len(parsed_lines) < 4:
        errors.append(f"Incomplete document fields ({len(parsed_lines)} lines extracted; minimum 4 required).")

    if len(extracted_dates) >= 2:
        sorted_dates = sorted(extracted_dates)
        if sorted_dates[-1] == sorted_dates[0]:
            errors.append("Conflicting identical dates detected across document fields.")
        if sorted_dates[-1].year < 2024:
            warnings.append(f"Document appears expired (latest date: {sorted_dates[-1].strftime('%Y-%m-%d')}).")

    all_norm_text = " ".join(item["text"] for item in parsed_lines)
    if re.search(r"\b(3[2-9]|[4-9]\d)[/-]\d{1,2}[/-]\d{4}\b", all_norm_text) or re.search(
        r"\b\d{4}[/-](1[3-9]|[2-9]\d)[/-]\d{1,2}\b", all_norm_text
    ):
        errors.append("Illogical date value out of calendar bounds.")

    avg_conf = round(sum(valid_confs) / len(valid_confs) * 100, 1) if valid_confs else 0.0
    is_consistent = len(errors) == 0

    return (
        {
            "lines": parsed_lines,
            "avg_confidence": avg_conf,
            "fields_count": len(parsed_lines),
        },
        {
            "is_consistent": is_consistent,
            "status_label": "CONSISTENT" if is_consistent else "INCONSISTENT",
            "errors": errors,
            "warnings": warnings,
            "dates_detected": [d.strftime("%Y-%m-%d") for d in sorted(extracted_dates)],
        },
    )


def evaluate_policy_and_build_response(
    ocr_report: dict,
    validation_report: dict,
    id_image: np.ndarray,
    id_face,
    selfie_ref_frame: np.ndarray,
    selfie_ref_face,
    consistency_timeline: list[dict],
    liveness_report: dict,
    threshold: float,
) -> dict:
    id_face_b64 = crop_face_to_base64(id_image, id_face)
    selfie_face_b64 = crop_face_to_base64(selfie_ref_frame, selfie_ref_face)
    similarity = float(compare_faces(recognizer, id_image, id_face, selfie_ref_frame, selfie_ref_face))

    min_consistency = min((p["similarity"] for p in consistency_timeline), default=1.0)
    is_consistent_person = min_consistency >= 0.35

    reasons = []
    if not liveness_report["is_live"]:
        decision = "REJECTED"
        title = "Rejected — Liveness Check Failed"
        reasons.append(f"Head rotation range ({liveness_report['yaw_range']}°) is below the 20° liveness requirement.")
    elif not is_consistent_person:
        decision = "REJECTED"
        title = "Rejected — Identity Swap Detected"
        reasons.append(f"Face consistency dropped across frames (min similarity: {min_consistency:.2f}).")
    elif similarity < (threshold - 0.12):
        decision = "REJECTED"
        title = "Rejected — Biometric Face Mismatch"
        reasons.append(f"Face similarity ({similarity * 100:.1f}%) falls below minimum acceptance margin.")
    elif (
        len(validation_report["errors"]) > 0
        or len(validation_report["warnings"]) > 0
        or similarity < threshold
    ):
        decision = "HUMAN_REVIEW"
        title = "Flagged — Escalated to Compliance Review"
        reasons.extend(validation_report["errors"])
        reasons.extend(validation_report["warnings"])
        if similarity < threshold:
            reasons.append(f"Face similarity ({similarity * 100:.1f}%) is in the gray zone below {threshold * 100:.0f}%.")
    else:
        decision = "VERIFIED"
        title = "Verified — Identity Confirmed"
        reasons.append("Document OCR, date consistency, 1:1 biometric match, and 3D head-pose liveness passed.")

    case_id = f"KYC-{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:3].upper()}"
    if decision == "HUMAN_REVIEW":
        REVIEW_QUEUE.insert(
            0,
            {
                "case_id": case_id,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "status": "PENDING",
                "similarity": round(similarity * 100, 1),
                "yaw_range": liveness_report["yaw_range"],
                "reasons": reasons,
                "id_face_b64": id_face_b64,
                "selfie_face_b64": selfie_face_b64,
            },
        )

    return {
        "case_id": case_id,
        "decision": decision,
        "decision_title": title,
        "decision_reason": " | ".join(reasons),
        "ocr": ocr_report,
        "data_validation": validation_report,
        "face_match": {
            "detected": True,
            "similarity": round(similarity, 3),
            "similarity_pct": round(similarity * 100, 1),
            "threshold_pct": round(threshold * 100, 1),
            "id_detection_score": round(float(id_face[-1]) * 100, 1),
            "selfie_detection_score": round(float(selfie_ref_face[-1]) * 100, 1),
            "id_face_b64": id_face_b64,
            "selfie_face_b64": selfie_face_b64,
        },
        "liveness": liveness_report,
        "consistency": consistency_timeline,
    }


class PoseRequest(BaseModel):
    image_b64: str


@app.post("/api/check-pose")
async def check_pose(body: PoseRequest):
    try:
        img = decode_base64_image(body.image_b64)
        return measure_frame_pose(img)
    except Exception as e:
        return {"face_count": 0, "yaw": None, "error": str(e)}


class LiveVerifyRequest(BaseModel):
    frames_b64: list[str]
    yaws: list[float]
    id_front_b64: str
    id_back_b64: str | None = None
    threshold: float = 0.45


@app.post("/api/verify-live")
async def verify_live_session(body: LiveVerifyRequest):
    temp_files = []
    try:
        if not body.frames_b64 or not body.id_front_b64:
            return JSONResponse(status_code=400, content={"error": "Missing live selfie frames or Front ID image."})

        session_id = uuid.uuid4().hex[:8]
        front_ocr_path = TEMP_DIR / f"{session_id}_front_ocr.png"
        id_front_img = decode_base64_image(body.id_front_b64)
        preprocess_id_for_ocr(id_front_img, front_ocr_path)
        temp_files.append(front_ocr_path)

        tagged_lines = [("Front", text, conf) for text, conf in extract_id_text(front_ocr_path)]

        if body.id_back_b64:
            back_ocr_path = TEMP_DIR / f"{session_id}_back_ocr.png"
            id_back_img = decode_base64_image(body.id_back_b64)
            preprocess_id_for_ocr(id_back_img, back_ocr_path)
            temp_files.append(back_ocr_path)
            tagged_lines.extend([("Back", text, conf) for text, conf in extract_id_text(back_ocr_path)])

        ocr_report, validation_report = validate_ocr_and_consistency(tagged_lines)

        id_faces = detect_faces(detector, id_front_img)
        center_frame = decode_base64_image(body.frames_b64[0])
        center_faces = detect_faces(detector, center_frame)

        if len(id_faces) != 1 or len(center_faces) != 1:
            return {
                "case_id": "N/A",
                "decision": "REJECTED",
                "decision_title": "Rejected — Face Count Mismatch",
                "decision_reason": f"Expected 1 face in ID Front ({len(id_faces)}) and Live Selfie ({len(center_faces)}).",
                "ocr": ocr_report,
                "data_validation": validation_report,
                "face_match": {"detected": False, "similarity_pct": 0.0, "threshold_pct": round(body.threshold * 100, 1)},
                "liveness": {"is_live": False, "yaw_range": 0.0, "max_left": 0.0, "max_right": 0.0, "trajectory": []},
                "consistency": [],
            }

        consistency_timeline = []
        for idx, f_b64 in enumerate(body.frames_b64[1:], start=1):
            f_img = decode_base64_image(f_b64)
            f_faces = detect_faces(detector, f_img)
            if len(f_faces) == 1:
                sim = compare_faces(recognizer, center_frame, center_faces[0], f_img, f_faces[0])
                consistency_timeline.append({"time": idx, "similarity": round(float(sim), 3)})

        yaws = body.yaws if body.yaws else [0.0]
        base_yaw = yaws[0]
        rel_yaws = [round(y - base_yaw, 1) for y in yaws]
        max_right = max(rel_yaws)
        max_left = min(rel_yaws)
        yaw_range = round(max_right - max_left, 1)

        liveness_report = {
            "is_live": yaw_range >= 20.0,
            "yaw_range": yaw_range,
            "max_right": max_right,
            "max_left": max_left,
            "trajectory": [{"time": f"Step {i + 1}", "yaw": y} for i, y in enumerate(rel_yaws)],
        }

        return evaluate_policy_and_build_response(
            ocr_report,
            validation_report,
            id_front_img,
            id_faces[0],
            center_frame,
            center_faces[0],
            consistency_timeline,
            liveness_report,
            body.threshold,
        )
    finally:
        for p in temp_files:
            if p.exists():
                p.unlink(missing_ok=True)


@app.post("/api/verify-uploaded-video")
async def verify_uploaded_video(
    threshold: float = Form(0.45),
    id_front_b64: str = Form(...),
    id_back_b64: str = Form(""),
    video_file: UploadFile = File(...),
):
    temp_files = []
    try:
        session_id = uuid.uuid4().hex[:8]
        front_ocr_path = TEMP_DIR / f"{session_id}_front_ocr.png"
        id_front_img = decode_base64_image(id_front_b64)
        preprocess_id_for_ocr(id_front_img, front_ocr_path)
        temp_files.append(front_ocr_path)

        video_ext = Path(video_file.filename or "selfie.mp4").suffix or ".mp4"
        video_path = TEMP_DIR / f"{session_id}_video{video_ext}"
        with video_path.open("wb") as f:
            shutil.copyfileobj(video_file.file, f)
        temp_files.append(video_path)

        tagged_lines = [("Front", text, conf) for text, conf in extract_id_text(front_ocr_path)]
        if id_back_b64:
            back_ocr_path = TEMP_DIR / f"{session_id}_back_ocr.png"
            id_back_img = decode_base64_image(id_back_b64)
            preprocess_id_for_ocr(id_back_img, back_ocr_path)
            temp_files.append(back_ocr_path)
            tagged_lines.extend([("Back", text, conf) for text, conf in extract_id_text(back_ocr_path)])

        ocr_report, validation_report = validate_ocr_and_consistency(tagged_lines)

        cap = cv2.VideoCapture(str(video_path))
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            cap.release()
            return JSONResponse(status_code=400, content={"error": "Could not decode uploaded video file."})

        id_faces = detect_faces(detector, id_front_img)
        first_faces = detect_faces(detector, first_frame)
        if len(id_faces) != 1 or len(first_faces) != 1:
            cap.release()
            return {
                "case_id": "N/A",
                "decision": "REJECTED",
                "decision_title": "Rejected — Face Count Mismatch",
                "decision_reason": f"Expected 1 face in ID ({len(id_faces)}) and Video ({len(first_faces)}).",
                "ocr": ocr_report,
                "data_validation": validation_report,
                "face_match": {"detected": False},
                "liveness": {"is_live": False, "yaw_range": 0.0, "max_left": 0.0, "max_right": 0.0, "trajectory": []},
                "consistency": [],
            }

        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = raw_fps if (isfinite(raw_fps) and 1.0 <= raw_fps <= 120.0) else 25.0
        sample_every = max(1, round(fps / 5))
        baseline_yaw = None
        trajectory = []
        consistency_timeline = []
        idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % sample_every == 0:
                    t_sec = round(idx / fps, 2)
                    pose = measure_frame_pose(frame)
                    if pose["yaw"] is not None:
                        if baseline_yaw is None:
                            baseline_yaw = pose["yaw"]
                        trajectory.append({"time": f"{t_sec}s", "yaw": round(pose["yaw"] - baseline_yaw, 1)})
                    if idx > 0:
                        faces = detect_faces(detector, frame)
                        if len(faces) == 1:
                            sim = compare_faces(recognizer, first_frame, first_faces[0], frame, faces[0])
                            consistency_timeline.append({"time": t_sec, "similarity": round(float(sim), 3)})
                idx += 1
        finally:
            cap.release()

        yaws = [p["yaw"] for p in trajectory] or [0.0]
        max_right = max(yaws)
        max_left = min(yaws)
        yaw_range = round(max_right - max_left, 1)

        liveness_report = {
            "is_live": yaw_range >= 20.0,
            "yaw_range": yaw_range,
            "max_right": max_right,
            "max_left": max_left,
            "trajectory": trajectory,
        }

        return evaluate_policy_and_build_response(
            ocr_report,
            validation_report,
            id_front_img,
            id_faces[0],
            first_frame,
            first_faces[0],
            consistency_timeline,
            liveness_report,
            threshold,
        )
    finally:
        for p in temp_files:
            if p.exists():
                p.unlink(missing_ok=True)


@app.get("/", response_class=HTMLResponse)
async def serve_home():
    html_file = PROJECT_DIR / "templates" / "index.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@app.get("/api/reviews")
async def get_reviews():
    return {"reviews": REVIEW_QUEUE}


class ReviewDecision(BaseModel):
    decision: str


@app.post("/api/reviews/{case_id}/decide")
async def decide_review(case_id: str, body: ReviewDecision):
    for item in REVIEW_QUEUE:
        if item["case_id"] == case_id:
            item["status"] = body.decision
            return {"ok": True, "case": item}
    return JSONResponse(status_code=404, content={"error": "Case not found"})