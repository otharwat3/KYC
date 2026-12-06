import os
import csv
from paddleocr import TextRecognition

model = TextRecognition(model_name="en_PP-OCRv5_mobile_rec", device="cpu")

fields = ["name", "id_number", "birth_date", "expiry_date"]
splits = ["train", "val", "test"]

file = open("results.csv", "w", newline="", encoding="utf-8")
writer = csv.writer(file)
writer.writerow(["Split", "Card", "Field", "Raw Text", "Text", "Confidence", "Status"])

file2 = open("extracted.csv", "w", newline="", encoding="utf-8")
writer2 = csv.writer(file2)
writer2.writerow(["case_id", "name", "id_number", "date_of_birth", "expiry_date", "ocr_confidence"])


def fix_id(text):
    if text.startswith("SYNTH-"):
        return "SYNTH-" + text[6:].replace("O", "0")
    return text


for split in splits:
    folder = "processed/" + split + "/"
    cards = os.listdir(folder)

    for card in cards:
        print(split, card)

        data = {}
        scores = []

        for field in fields:
            img = folder + card + "/" + field + ".png"
            result = model.predict(img)

            for r in result:
                text = r["rec_text"]
                confidence = r["rec_score"]
                raw_text = text

                if text == "EP":
                    text = ""

                if field == "id_number":
                    text = fix_id(text)

                if field == "birth_date":
                    out_field = "date_of_birth"
                else:
                    out_field = field

                data[out_field] = text
                scores.append(confidence)

                if confidence < 0.6 or text == "":
                    status = "Unreadable"
                else:
                    status = "Readable"

                print(field, text, confidence, status)

                writer.writerow([split, card, out_field, raw_text, text, confidence, status])

        writer2.writerow([
            card,
            data.get("name", ""),
            data.get("id_number", ""),
            data.get("date_of_birth", ""),
            data.get("expiry_date", ""),
            min(scores) if scores else 0
        ])

file.close()
file2.close()