from google import genai
from google.genai import types
import base64
import re
import time

GEMINI_API_KEY = "AIzaSyAd-U4YLEdRQpLdRECwbKYw49ndXYThpzU"
client = genai.Client(api_key=GEMINI_API_KEY)

def ask_document(image_bytes: bytes, question: str) -> dict:
    try:
        if image_bytes[:3] == b'\xff\xd8\xff':
            mime_type = "image/jpeg"
        elif image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
            mime_type = "image/png"
        else:
            mime_type = "image/jpeg"

        prompt = f"""তুমি বাংলাদেশের দৃষ্টি প্রতিবন্ধী ব্যবহারকারীদের সহকারী।
ব্যবহারকারীর প্রশ্ন: "{question}"
নির্দেশনা:
- শুধুমাত্র প্রশ্নের উত্তর দাও
- ডকুমেন্ট বাংলায় হলে বাংলায় উত্তর দাও
- ডকুমেন্ট ইংরেজিতে হলে ইংরেজিতে উত্তর দাও  
- উত্তর সংক্ষিপ্ত রাখো
উত্তর:"""

        # Retry up to 3 times on rate limit
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=[
                        types.Part.from_bytes(
                            data=image_bytes,
                            mime_type=mime_type,
                        ),
                        types.Part.from_text(text=prompt),
                    ]
                )
                answer = response.text.strip()
                bangla_pattern = re.compile(r'[\u0980-\u09FF]')
                language = 'bangla' if bangla_pattern.search(answer) else 'english'
                return {
                    'success': True,
                    'answer': answer,
                    'language': language
                }
            except Exception as e:
                if '429' in str(e) and attempt < 2:
                    time.sleep(5)
                    continue
                raise e

    except Exception as e:
        error_msg = str(e)
        if '429' in error_msg:
            return {
                'success': False,
                'answer': 'অনেক বেশি request হয়েছে। একটু পরে আবার চেষ্টা করুন।',
                'language': 'bangla'
            }
        return {
            'success': False,
            'answer': f'সমস্যা হয়েছে। আবার চেষ্টা করুন।',
            'language': 'bangla'
        }