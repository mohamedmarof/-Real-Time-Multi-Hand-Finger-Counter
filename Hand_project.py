import cv2
import math
import mediapipe as mp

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
    # نزّلنا القيمة عشان نخلي الموديل "سمح" أكتر مش متشدد
    # يعني هيقبل يكتشف/يتابع الإيد حتى لو مش واثق فيها 100%
    # ده بيحسّن الكشف مع إضاءة ضعيفة أو زوايا غريبة أو حركة سريعة
    # لكن في المقابل ممكن يزوّد شوية false positives
    min_hand_detection_confidence=0.3,   # كانت افتراضيًا حوالي 0.5
    min_hand_presence_confidence=0.3,    # كانت افتراضيًا حوالي 0.5
    min_tracking_confidence=0.3          # كانت افتراضيًا حوالي 0.5
)
detector = HandLandmarker.create_from_options(options)


# ==========================
# دالة تحسب المسافة بين نقطتين (بأبعاد x, y, z)
# استخدام z مهم عشان الحساب يفضل صح
# حتى لو اليد اتلفت ووشها أو ضهرها للكاميرا
# ==========================
def distance_3d(p1, p2):
    return math.sqrt(
        (p1.x - p2.x) ** 2 +
        (p1.y - p2.y) ** 2 +
        (p1.z - p2.z) ** 2
    )


# ==========================
# دالة تحسب عدد الأصابع المرفوعة في يد واحدة
# الفكرة: نقارن بعد طرف كل إصبع عن "قاعدة الكف"
# لو بعيد = مفرود / لو قريب = مقفول
# ==========================
def count_fingers(landmarks):
    palm_base = landmarks[0]          # الرسغ (نقطة مرجعية)
    hand_ref = landmarks[9]           # قاعدة الإصبع الأوسط (لتحديد حجم اليد)
    hand_size = distance_3d(palm_base, hand_ref)
    if hand_size == 0:
        hand_size = 1

    count = 0

    # ---- الإبهام (منطق مختلف عن باقي الأصابع) ----
    # حركة الإبهام أفقية عبر الكف، مش لفوق وتحت زي باقي الأصابع
    # فبنقارن طرفه بقاعدة السبابة (5) بدل الرسغ
    thumb_tip = landmarks[4]
    index_mcp = landmarks[5]
    thumb_dist = distance_3d(thumb_tip, index_mcp) / hand_size

    # لو الإبهام بعيد عن قاعدة السبابة يبقى مفرود، لو قريب يبقى مقفول جوه الكف
    # نزّلنا القيمة من 0.6 لـ 0.4 عشان يبقى أسهل إنه يعتبر الإبهام مفرود
    if thumb_dist > 0.4:
        count += 1

    # ---- باقي الأصابع (تعتمد على البعد عن الرسغ) ----
    fingers = [
        (8, 6),    # السبابة
        (12, 10),  # الوسطى
        (16, 14),  # البنصر
        (20, 18),  # الخنصر
    ]

    # ---- (1) تغيير threshold حساب الإصبع المفرود ----
    # كانت 1.15 أصلًا، وكنا رفعناها لـ 1.3 (متشدد)
    # دلوقتي نزّلناها لـ 1.08 عشان يبقى أسهل إن الإصبع يتحسب "مفرود"
    # حتى لو مش مفرود بالكامل / مايل شوية
    # النتيجة المتوقعة: تحسّن كشف الأصابع (سماحية أكتر)
    # لكن ممكن يحسب إصبع مقفول جزئيًا على إنه مفرود أحيانًا
    finger_extend_threshold = 1.08   # كانت 1.15 ثم 1.3، دلوقتي أسهل

    for tip_id, pip_id in fingers:
        tip = landmarks[tip_id]
        pip = landmarks[pip_id]

        tip_dist = distance_3d(tip, palm_base) / hand_size
        pip_dist = distance_3d(pip, palm_base) / hand_size

        # لو طرف الإصبع أبعد بوضوح عن الرسغ من المفصل يبقى مفرود
        if tip_dist > pip_dist * finger_extend_threshold:
            count += 1

    return count


# ==========================
# تشغيل الكاميرا
# ==========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

window_name = "Finger Counter"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

# ---- (2) لون النقاط (الـ tick) بقى سماوي (Cyan) بدل الأخضر ----
# BGR في OpenCV مش RGB
# Cyan = (255, 255, 0) بالـ BGR
TICK_COLOR = (255, 255, 0)  # Cyan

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

    # اكتب الإجمالي فوق الشاشة
    cv2.putText(
        frame, f"Fingers: {total}", (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3
    )

    # عرض عدد الأيدي المكتشفة (مفيد لاختبار دعم الـ 6 أيدي)
    hands_count = len(result.hand_landmarks) if result.hand_landmarks else 0
    cv2.putText(
        frame, f"Hands: {hands_count}", (30, 110),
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
