import cv2
import math
import mediapipe as mp
from collections import deque, Counter

# ==========================
# إعداد MediaPipe Hand Landmarker
# ==========================
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,

    # ---- (3) بقى بيتعامل مع لغاية 6 إيدين مش 2 بس ----
    num_hands=6,

    # ---- (1) تغيير الـ threshold بتاع الكشف/التتبع ----
    # القيم الافتراضية عادة بتكون حوالي 0.5
    # نزّلناها أكتر (لـ 0.2) عشان الموديل يبقى حساس جدًا
    # ويمسك اليد والأصابع حتى لو الثقة مش عالية
    # ده بيحسّن الحساسية جدًا لكن ممكن يزوّد الاهتزاز/false positives شوية
    # لو حسيت إنها بقت حساسة أوي (بترعش/بتتوهم إيدين مش موجودة) ارفعها شوية تاني
    min_hand_detection_confidence=0.2,   # كانت 0.3 قبل كده
    min_hand_presence_confidence=0.2,    # كانت 0.3 قبل كده
    min_tracking_confidence=0.2          # كانت 0.3 قبل كده
)
detector = HandLandmarker.create_from_options(options)


# ==========================
# دالة تحسب الزاوية عند نقطة "b" بين النقطتين "a" و "c"
# دي أدق طريقة لمعرفة الإصبع مفرود ولا مقفول:
# لو المفصل (b) شبه مفرود في خط مستقيم بين a و c -> الزاوية قريبة من 180 درجة
# لو المفصل مكسور (الإصبع مقفول) -> الزاوية بتصغر (تقرب من 90 أو أقل)
# الطريقة دي بتفضل صح حتى لو اليد اتلفت أو مالت لأي اتجاه
# لأنها بتقيس "انحناء" المفصل نفسه مش المسافة من الرسغ
# ==========================
def calculate_angle(a, b, c):
    ba = (a.x - b.x, a.y - b.y, a.z - b.z)
    bc = (c.x - b.x, c.y - b.y, c.z - b.z)

    dot = ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2]
    norm_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2 + ba[2] ** 2)
    norm_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2 + bc[2] ** 2)

    if norm_ba == 0 or norm_bc == 0:
        return 180.0

    cos_angle = dot / (norm_ba * norm_bc)
    cos_angle = max(-1.0, min(1.0, cos_angle))  # حماية من أخطاء التقريب
    return math.degrees(math.acos(cos_angle))


# ==========================
# دالة تحسب عدد الأصابع المرفوعة في يد واحدة
# بتحسب زاوية كل إصبع عند مفصله الأوسط
# لو الزاوية أكبر من الـ threshold يبقى الإصبع مفرود (خط شبه مستقيم)
# ==========================
def count_fingers(landmarks):
    count = 0

    # ---- (1) الـ threshold بتاع الزاوية ----
    # 180 = إصبع مفرود بالكامل تمامًا (خط مستقيم)
    # كل ما الرقم يقل، كل ما بقينا "متسامحين" أكتر مع إصبع مش مفرود 100%
    # 160 قيمة متوازنة كويسة، لو لسه بيغلط جرب تنزلها لـ 150 أو ترفعها لـ 165
    FINGER_ANGLE_THRESHOLD = 160

    # كل إصبع بيتحدد بثلاث نقط: (قاعدته MCP - مفصله الأوسط - طرفه TIP)
    # وبنحسب الزاوية عند المفصل الأوسط
    fingers = [
        (2, 3, 4),     # الإبهام: MCP(2) - IP(3) - TIP(4)
        (5, 6, 8),     # السبابة: MCP(5) - PIP(6) - TIP(8)
        (9, 10, 12),   # الوسطى: MCP(9) - PIP(10) - TIP(12)
        (13, 14, 16),  # البنصر: MCP(13) - PIP(14) - TIP(16)
        (17, 18, 20),  # الخنصر: MCP(17) - PIP(18) - TIP(20)
    ]

    for mcp_id, mid_id, tip_id in fingers:
        mcp = landmarks[mcp_id]
        mid = landmarks[mid_id]
        tip = landmarks[tip_id]

        angle = calculate_angle(mcp, mid, tip)

        if angle > FINGER_ANGLE_THRESHOLD:
            count += 1

    return count


# ==========================
# تشغيل الكاميرا
# ==========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

# ---- ضبط إعدادات الكاميرا عشان تحسّن جودة الكشف ----
# دقة أعلى = تفاصيل أكتر لليد = دقة تتبع أحسن (لكن أبطأ شوية)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
# تقليل الـ buffer عشان الصورة تيجي "لايف" مش متأخرة (latency أقل)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
# لو الكاميرا بتدعمها، الـ FPS الأعلى بيحسّن سلاسة التتبع
cap.set(cv2.CAP_PROP_FPS, 30)

window_name = "Finger Counter"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

# ---- (2) لون النقاط (الـ tick) بقى سماوي (Cyan) بدل الأخضر ----
# BGR في OpenCV مش RGB
# Cyan = (255, 255, 0) بالـ BGR
TICK_COLOR = (255, 255, 0)  # Cyan

# ---- تحويل الأرقام لكلمات إنجليزية (ONE, TWO, ...) ----
# لحد 10 أصابع (اليدين مع بعض) ولحد 6 أيادي
NUMBER_WORDS = {
    0: "ZERO",
    1: "ONE",
    2: "TWO",
    3: "THREE",
    4: "FOUR",
    5: "FIVE",
    6: "SIX",
    7: "SEVEN",
    8: "EIGHT",
    9: "NINE",
    10: "TEN",
}


def number_to_word(n):
    return NUMBER_WORDS.get(n, str(n))  # لو الرقم برا القاموس يكتبه رقم عادي كـ fallback


# ---- تنعيم القراءة عبر آخر كام فريم ----
# بدل ما الرقم "يرفرف" بين 3 و 4 كل فريم بسبب رعشة بسيطة
# بناخد أكتر رقم تكرر في آخر 5 فريمات ونعرضه
# ده بيخلي الرقم يبان أثبت وأدق، مش أبطأ محسوس
SMOOTHING_WINDOW = 5
finger_history = deque(maxlen=SMOOTHING_WINDOW)

timestamp = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(mp_image, timestamp)
    timestamp += 33

    total = 0

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            # رسم نقاط اليد (Tick) باللون السماوي (Cyan)
            for lm in hand:
                x = int(lm.x * frame.shape[1])
                y = int(lm.y * frame.shape[0])
                cv2.circle(frame, (x, y), 5, TICK_COLOR, -1)

            # عدد أصابع اليد دي وضيفه للإجمالي
            total += count_fingers(hand)

    # ---- تنعيم الرقم قبل عرضه ----
    finger_history.append(total)
    smoothed_total = Counter(finger_history).most_common(1)[0][0]

    # اكتب الإجمالي فوق الشاشة (بالكلمة الإنجليزية مش بالرقم)
    cv2.putText(
        frame, f"Fingers: {number_to_word(smoothed_total)}", (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
    )

    # عرض عدد الأيدي المكتشفة (بالكلمة الإنجليزية برضو)
    hands_count = len(result.hand_landmarks) if result.hand_landmarks else 0
    cv2.putText(
        frame, f"Hands: {number_to_word(hands_count)}", (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
    )

    cv2.imshow(window_name, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
