from ultralytics import YOLO
import numpy as np
from PIL import Image
import io

TAKA_DENOMINATIONS = {
    'two_taka': 2, 'five_taka': 5, 'ten_taka': 10, 'twenty_taka': 20,
    'fifty_taka': 50, 'one_hundred_taka': 100, 'two_hundred_taka': 200,
    'five_hundred_taka': 500, 'one_thousand_taka': 1000,
    'old_2': 2, 'old_5': 5, 'old_10': 10, 'old_20': 20,
    'old_50': 50, 'old_100': 100, 'old_200': 200,
    'old_500': 500, 'old_1000': 1000,
    'new_2': 2, 'new_5': 5, 'new_10': 10, 'new_20': 20,
    'new_50': 50, 'new_100': 100, 'new_200': 200,
    'new_500': 500, 'new_1000': 1000,
    '2': 2, '5': 5, '10': 10, '20': 20,
    '50': 50, '100': 100, '200': 200,
    '500': 500, '1000': 1000,
}

BANGLA_SPEECH = {
    2: "দুই টাকা",
    5: "পাঁচ টাকা",
    10: "দশ টাকা",
    20: "বিশ টাকা",
    50: "পঞ্চাশ টাকা",
    100: "একশো টাকা",
    200: "দুইশো টাকা",
    500: "পাঁচশো টাকা",
    1000: "এক হাজার টাকা"
}

BANGLA_TOTAL = {
    2: "দুই", 5: "পাঁচ", 10: "দশ", 20: "বিশ",
    50: "পঞ্চাশ", 100: "একশো", 200: "দুইশো",
    500: "পাঁচশো", 1000: "এক হাজার",
    1100: "এক হাজার একশো", 1200: "এক হাজার দুইশো",
    1500: "এক হাজার পাঁচশো", 2000: "দুই হাজার",
    2500: "দুই হাজার পাঁচশো", 3000: "তিন হাজার",
}

def number_to_bangla(amount):
    if amount == 0:
        return "শূন্য"
    if amount in BANGLA_TOTAL:
        return BANGLA_TOTAL[amount]

    thousands = amount // 1000
    remainder = amount % 1000
    hundreds = remainder // 100
    tens = remainder % 100

    thousand_words = {
        1: "এক", 2: "দুই", 3: "তিন", 4: "চার",
        5: "পাঁচ", 6: "ছয়", 7: "সাত", 8: "আট", 9: "নয়"
    }
    hundred_words = {
        1: "একশো", 2: "দুইশো", 3: "তিনশো", 4: "চারশো",
        5: "পাঁচশো", 6: "ছয়শো", 7: "সাতশো", 8: "আটশো", 9: "নয়শো"
    }
    tens_words = {
        1: "দশ", 2: "বিশ", 3: "ত্রিশ", 4: "চল্লিশ",
        5: "পঞ্চাশ", 6: "ষাট", 7: "সত্তর", 8: "আশি", 9: "নব্বই",
        10: "দশ", 11: "এগারো", 12: "বারো", 13: "তেরো",
        14: "চৌদ্দ", 15: "পনেরো", 16: "ষোল", 17: "সতেরো",
        18: "আঠারো", 19: "উনিশ", 20: "বিশ"
    }

    result = ""
    if thousands > 0:
        result += thousand_words.get(thousands, str(thousands)) + " হাজার "
    if hundreds > 0:
        result += hundred_words.get(hundreds, "") + " "
    if tens > 0:
        result += tens_words.get(tens, str(tens))

    return result.strip()


model = None


def load_model():
    global model
    try:
        model = YOLO("currency_model.pt")
        print("✅ Currency model loaded successfully")
        # Print class names so we can see what model expects
        print(f"📋 Model classes: {model.names}")
    except Exception as e:
        print(f"⚠️ Model not found: {e}")
        model = None


def detect_currency(image_bytes: bytes) -> dict:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
# Resize to speed up inference
if image.width > 640 or image.height > 640:
    image = image.resize((640, 640), Image.LANCZOS)
        image_np = np.array(image)

        detected_notes = []
        total_amount = 0

        if model is None:
            return {
                "success": False,
                "bangla_speech": "মডেল প্রস্তুত নেই।",
                "detected_notes": [],
                "total_amount": 0
            }

        results = model(image_np, conf=0.6, iou=0.5)

        for result in results:
            print(f"📊 Detections: {len(result.boxes)}")
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                confidence = float(box.conf[0])
                print(f"  → Class: {class_name}, Confidence: {confidence:.2f}")

                denomination = TAKA_DENOMINATIONS.get(class_name, 0)

                # Try matching by number if name not found
                if denomination == 0:
                    for key, val in TAKA_DENOMINATIONS.items():
                        if key in class_name or class_name in key:
                            denomination = val
                            break

                if denomination > 0 and confidence > 0.3:
                    detected_notes.append({
                        "denomination": denomination,
                        "confidence": round(confidence, 2),
                        "class_name": class_name,
                        "bangla_name": BANGLA_SPEECH.get(denomination, f"{denomination} টাকা")
                    })
                    total_amount += denomination

        if len(detected_notes) == 0:
            bangla_speech = "কোনো টাকা সনাক্ত হয়নি। ভালো আলোতে আবার চেষ্টা করুন।"
        elif len(detected_notes) == 1:
            note = detected_notes[0]
            bangla_speech = f"{note['bangla_name']} সনাক্ত হয়েছে।"
        else:
            note_list = ", ".join([n['bangla_name'] for n in detected_notes])
            bangla_speech = (
                f"{note_list} সনাক্ত হয়েছে। "
                f"মোট {number_to_bangla(total_amount)} টাকা।"
            )

        return {
            "success": True,
            "detected_notes": detected_notes,
            "total_amount": total_amount,
            "bangla_speech": bangla_speech,
            "total_bangla": f"মোট {number_to_bangla(total_amount)} টাকা",
        }

    except Exception as e:
        print(f"❌ Detection error: {e}")
        return {
            "success": False,
            "bangla_speech": "সমস্যা হয়েছে। আবার চেষ্টা করুন।",
            "detected_notes": [],
            "total_amount": 0,
            "error": str(e)
        }


load_model()