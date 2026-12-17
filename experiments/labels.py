"""Version 1. Each extra phrase is paired with its Arabic translation."""
import unicodedata

from models.label_mapping import build_labels

SIMPLE = {
    "people": ("person", "شخص"), "team": ("person", "شخص"),
    "manager": ("person", "شخص"), "cc": ("person", "شخص"),
    "places": ("location", "موقع"), "place": ("location", "موقع"),
    "location": ("location", "موقع"), "radius": ("distance", "مسافة"),
    "title": ("task", "مهمة"), "text": ("statement", "عبارة"),
    "count": ("number", "رقم"), "top_n": ("number", "رقم"),
    "branch_count": ("number", "رقم"), "time_window": ("time range", "نطاق زمني"),
    "person_role": ("relationship", "علاقة"), "job_action": ("action", "إجراء"),
    "recurrence": ("frequency", "تكرار"), "field": ("attribute", "صفة"),
    "event": ("event", "حدث"), "brands": ("brand", "علامة تجارية"),
    "brand": ("brand", "علامة تجارية"), "query": ("keyword", "كلمة مفتاحية"),
    "content": ("message", "رسالة"), "notes": ("note", "ملاحظة"),
    "action": ("action", "إجراء"), "date_to": ("end date", "تاريخ النهاية"),
    "event_date": ("date", "تاريخ"), "event_time": ("time", "وقت"),
}

ROLE = {
    "event_date": ("existing meeting date", "تاريخ الاجتماع الحالي"),
    "event_time": ("existing meeting time", "وقت الاجتماع الحالي"),
    "title": ("task description", "وصف المهمة"),
    "recurrence": ("repetition frequency", "معدل التكرار"),
    "time_window": ("availability period", "فترة التوفر"),
    "count": ("number of results", "عدد النتائج"),
    "person_role": ("contact role", "دور جهة الاتصال"),
    "field": ("user profile attribute", "صفة الملف الشخصي للمستخدم"),
    "job_action": ("automation instruction", "تعليمات الأتمتة"),
    "text": ("personal information", "معلومات شخصية"),
    "places": ("locations for comparison", "مواقع للمقارنة"),
    "place": ("target site", "الموقع المطلوب"),
    "figures": ("business cost or budget", "تكلفة المشروع أو ميزانيته"),
    "event": ("meeting title", "عنوان الاجتماع"),
    "query": ("search keywords", "كلمات البحث"),
    "notes": ("additional task details", "تفاصيل إضافية للمهمة"),
}

LONG = {
    "title": ("action or task the user wants to complete", "الإجراء أو المهمة التي يريد المستخدم إنجازها"),
    "due": ("date by which a task should be completed", "التاريخ المحدد لإنجاز المهمة"),
    "people": ("names of people involved in the request", "أسماء الأشخاص المعنيين بالطلب"),
    "event_date": ("date identifying the original meeting", "التاريخ الذي يحدد الاجتماع الأصلي"),
    "event_time": ("time identifying the original meeting", "وقت الاجتماع الأصلي"),
    "places": ("names of locations to compare", "أسماء المواقع المطلوب مقارنتها"),
    "place": ("location of the proposed business", "موقع النشاط التجاري المقترح"),
    "recurrence": ("how often the event repeats", "عدد مرات تكرار الحدث"),
    "time_window": ("period of time to search for availability", "الفترة الزمنية للبحث عن التوفر"),
    "text": ("new information about the user", "المعلومات الجديدة عن المستخدم"),
    "count": ("how many results the user requests", "عدد النتائج التي يطلبها المستخدم"),
    "field": ("which part of the user profile to change", "الجزء المطلوب تغييره في ملف المستخدم"),
    "person_role": ("how this person relates to the user", "صلة هذا الشخص بالمستخدم"),
    "job_action": ("action to perform on the scheduled job", "الإجراء المطلوب للمهمة المجدولة"),
}

# Raw slot names and readable role descriptions can have different translations.
RAW = dict(line.split(" ", 1) for line in """action إجراء
assistant_name اسم المساعد
branch_count عدد الفروع
brand علامة تجارية
brands علامات تجارية
business_type نوع النشاط التجاري
cc نسخة إلى
change تغيير
city مدينة
content محتوى
count عدد
criteria معايير
date تاريخ
date_to تاريخ النهاية
department قسم
due استحقاق
duration مدة
each_meeting كل اجتماع
event حدث
event_date تاريخ الحدث
event_time وقت الحدث
field حقل
figures أرقام
file_ref مرجع الملف
floor_area مساحة الأرضية
focus تركيز
job_action إجراء المهمة
job_title مسمى وظيفي
kind نوع
location موقع
manager مدير
minutes_before دقائق قبل
note ملاحظة
notes ملاحظات
people أشخاص
person شخص
person_role دور الشخص
place مكان
places أماكن
priority أولوية
property_type نوع العقار
query استعلام
radius نصف القطر
recurrence تكرار
scope نطاق
sections أقسام
send_at وقت الإرسال
shift إزاحة
state حالة
status وضع
subject موضوع
team فريق
text نص
thread سلسلة رسائل
time وقت
time_window فترة زمنية
title عنوان
top_n أعلى عدد
topic موضوع النقاش
until حتى
value قيمة
within_days خلال أيام""".splitlines())

READABLE = dict(line.split(" ", 1) for line in """action إجراء مجدول
cc مستلم نسخة البريد الإلكتروني
change تعليمات التعديل
content نص البريد الإلكتروني
count العدد المطلوب
criteria تغيير معايير الاختيار
due تاريخ الاستحقاق
each_meeting نطاق الاجتماعات
event اسم الاجتماع أو الحدث
event_date تاريخ الحدث الحالي
event_time وقت الحدث الحالي
field حقل الملف الشخصي
focus توفر التقويم
job_action إجراء المهمة المجدولة
kind فئة التذكير
location موقع الاجتماع
minutes_before مدة التنبيه المسبق
note ملاحظة مرفقة
notes ملاحظات المهمة
people المشاركون أو المستلمون
person_role صلة الشخص
scope نطاق الرسالة
send_at تاريخ ووقت الإرسال
shift تعديل الوقت
state حالة التذكير
subject موضوع البريد الإلكتروني
team أعضاء الفريق
text عبارة تحديث الملف الشخصي
thread سلسلة البريد الإلكتروني
until تاريخ النهاية
value قيمة الملف الشخصي
within_days فترة البحث بالأيام
brand العلامة التجارية للمستخدم
brands العلامات التجارية المقارنة
figures مبلغ مالي
place موقع منفرد
places مواقع المقارنة
radius نصف قطر البحث
top_n عدد النتائج المطلوبة""".splitlines())


def arabic(text):
    return any(c.isalpha() and "ARABIC" in unicodedata.name(c, "") for c in text)


def phrases(x, strategy):
    if strategy == "raw":
        return {k:(k, RAW.get(k, k)) for k in x.to_extract}
    readable = build_labels(x.to_extract, x.input_types, "readable")
    result = {}
    for k, en in readable.items():
        pair = en, READABLE.get(k, RAW.get(k, k))
        if k == "query":
            pair = en, "عنوان المهمة للبحث" if x.input_types[k]=="title" else "عبارة البحث"
        if k in ("date", "time") and "event_"+k in readable:
            pair = en, RAW.get(k, k)+" الحدث الجديد المقترح"
        if strategy == "simple" or (strategy == "hybrid" and
                x.input_types[k] not in {"title","text","job_action","person_role","profile_field","recurrence"}
                and k not in {"cc","event_date","event_time","date","time"}):
            pair = SIMPLE.get(k,pair)
        elif strategy in ("role","hybrid","descriptive"):
            pair = ROLE.get(k,pair)
            if k in ("date","time") and "event_"+k in readable:
                pair = "proposed meeting "+k, RAW.get(k, k)+" الاجتماع المقترح"
            if k == "people":
                pair = (("email recipient","مستلم البريد الإلكتروني")
                        if readable.keys() & {"cc","subject","thread","send_at","content"}
                        else ("meeting participant","مشارك في الاجتماع"))
            if strategy == "descriptive":
                pair = LONG.get(k, ("explicitly mentioned "+pair[0],pair[1]+" المذكور صراحة"))
        result[k] = pair
    return result


def translate(x, c):
    labels = {}
    for slot,(en,ar) in phrases(x,c.labels).items():
        if c.context == "aware" and x.previously_extracted:
            if slot in x.previously_extracted:
                en,ar = "updated "+en,ar+" المحدث"
            else:
                en,ar = "new "+en,ar+" الجديد"
        variants = {"english":[en], "arabic":[ar if arabic(x.message) else en],
                    "ar_first":[ar+" / "+en], "arabic_only":[ar], "both":[en+" / "+ar], "separate":[en,ar]}[c.language]
        for label in variants:
            suffix = RAW.get(slot,slot) if label == ar else slot.replace("_"," ")
            while label in labels:
                label += " ("+suffix+")"
            labels[label] = slot
    return labels
