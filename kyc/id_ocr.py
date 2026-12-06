import argparse
from pathlib import Path
from paddleocr import PaddleOCR


if __package__:
    from .model_paths import TEXT_DETECTOR, TEXT_RECOGNIZER
else:  # Support running this file directly.
    from model_paths import TEXT_DETECTOR, TEXT_RECOGNIZER

DETECTOR_NAME = "PP-OCRv5_mobile_det"
RECOGNIZER_NAME = "arabic_PP-OCRv5_mobile_rec"

_OCR_INSTANCE: PaddleOCR | None = None


def get_ocr_engine() -> PaddleOCR:
    global _OCR_INSTANCE
    if _OCR_INSTANCE is not None:
        return _OCR_INSTANCE

    for model_dir in (TEXT_DETECTOR, TEXT_RECOGNIZER):
        for filename in ("inference.json", "inference.pdiparams", "inference.yml"):
            model_file = model_dir / filename
            if not model_file.is_file():
                raise FileNotFoundError(f"OCR model file not found: {model_file}")

    _OCR_INSTANCE = PaddleOCR(
        text_detection_model_name=DETECTOR_NAME,
        text_detection_model_dir=str(TEXT_DETECTOR),
        text_recognition_model_name=RECOGNIZER_NAME,
        text_recognition_model_dir=str(TEXT_RECOGNIZER),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        enable_mkldnn=False,
    )
    return _OCR_INSTANCE


def extract_id_text(image_path: Path) -> list[tuple[str, float]]:
    if not image_path.is_file():
        raise FileNotFoundError(f"ID image not found: {image_path}")

    ocr = get_ocr_engine()
    lines = []
    for result in ocr.predict(input=str(image_path)):
        for text, score in zip(result["rec_texts"], result["rec_scores"]):
            text = text.strip()
            if text:
                lines.append((text, float(score)))

    return lines


def print_id_text(lines: list[tuple[str, float]]) -> None:
    print("ID OCR | Recognized text")
    if not lines:
        print("  No text recognized.")
        return

    for text, confidence in lines:
        print(f"  [{confidence:.3f}] {text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read Arabic text from an ID photo.")
    parser.add_argument("image", type=Path, help="Path to a synthetic ID photo")
    args = parser.parse_args()

    print_id_text(extract_id_text(args.image))


if __name__ == "__main__":
    main()
