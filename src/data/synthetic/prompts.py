"""
Prompts for synthetic diary generation and cross-LLM auditing.

Label meanings are anchored with short Vietnamese descriptions of the 7 UIT-VSMEC labels.
VSMEC sentences are deliberately NOT used as few-shot examples: they are social-media posts,
not diary entries, and the VSMEC test set must stay unseen by the generators.
"""

import json
import re

from ...utils.emotion_constants import DEFAULT_EMOTION_LABELS, LABEL_BY_LOWERCASE

# (Vietnamese name, meaning) per label, in label-id order, which is also the order the auditor
# sees them in. Some meanings state where the emotion ends, to separate easily confused labels.
LABEL_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "Enjoyment": ("vui vẻ", "niềm vui, hạnh phúc, hài lòng, thích thú hoặc tự hào"),
    "Sadness": ("buồn bã", "nỗi buồn, thất vọng, cô đơn, tiếc nuối, tủi thân hoặc chán nản"),
    "Anger": (
        "tức giận",
        "giận dữ, bực bội, cáu gắt hoặc phẫn nộ với người hay việc gây ra điều sai trái, muốn "
        "phản ứng, lên tiếng hoặc trách móc; khác với buồn hay tủi thân vì bị tổn thương",
    ),
    "Fear": (
        "sợ hãi",
        "nỗi sợ, lo lắng, bất an hoặc hoảng hốt trước một mối nguy hay điều xấu có thể sắp xảy "
        "ra; khác với nỗi buồn về điều đã mất",
    ),
    "Disgust": (
        "ghê tởm",
        "cảm giác ghê tởm, kinh tởm, buồn nôn hoặc khinh bỉ trước một hành vi, sự việc bẩn thỉu "
        "hay đồi bại, khác với bực bội hay tức giận",
    ),
    "Surprise": (
        "ngạc nhiên",
        "sự bất ngờ, ngỡ ngàng, sửng sốt trước điều không lường trước; cảm giác bất ngờ là chính, "
        "không để niềm vui hay nỗi buồn về sự việc lấn át",
    ),
    "Other": (
        "trung tính",
        "không thể hiện rõ cảm xúc nào trong 6 cảm xúc còn lại; chỉ ghi lại diễn biến một sự việc "
        "thường ngày, không khen chê, không nêu cảm nhận hay suy ngẫm của người viết, kể cả ở câu "
        "cuối",
    ),
}
assert set(LABEL_DESCRIPTIONS) == set(DEFAULT_EMOTION_LABELS.values())

GENERATION_SYSTEM_PROMPT = "Bạn là một người Việt Nam đang viết nhật ký cá nhân của chính mình."

# Placeholders: {label_vi} {description} {van_phong} {do_dai} {ngu_canh}.
GENERATION_USER_TEMPLATE = (
    "Hãy viết một đoạn nhật ký bằng tiếng Việt.\n"
    "\n"
    "Yêu cầu:\n"
    "- Viết ở ngôi thứ nhất, giọng văn nhật ký cá nhân đời thường, như đang viết cho chính "
    "mình đọc. Đây KHÔNG phải bài đăng mạng xã hội: không hashtag, không emoji, không nhắn "
    "gửi người đọc, không kết thúc bằng lời chào như viết thư.\n"
    "- Chỉ dùng tiếng Việt, không chèn từ hay câu tiếng Anh, tiếng Trung.\n"
    "- Cảm xúc chủ đạo: {label_vi} ({description}).\n"
    '- Hãy nghĩ ra một tình huống cụ thể thuộc ngữ cảnh "{ngu_canh}" phù hợp với cảm xúc '
    "chủ đạo trên.\n"
    "- Thể hiện cảm xúc qua sự việc, suy nghĩ và phản ứng của người viết; hạn chế gọi thẳng "
    "tên cảm xúc hoặc tự tổng kết cảm xúc của mình, và không lặp lại nguyên văn các từ trong "
    "phần mô tả cảm xúc ở trên.\n"
    "- Văn phong: {van_phong}. Cách xưng hô và dùng từ phải khớp với văn phong này.\n"
    "- Độ dài: {do_dai}.\n"
    "- Chỉ trả về nội dung đoạn nhật ký, không tiêu đề, không giải thích hay bình luận thêm."
)

AUDIT_SYSTEM_PROMPT = "Bạn là người kiểm định dữ liệu cảm xúc tiếng Việt."

AUDIT_USER_TEMPLATE = (
    "Đọc đoạn nhật ký dưới đây và trả lời 2 câu hỏi.\n"
    "\n"
    'Đoạn nhật ký:\n"""\n{text}\n"""\n'
    "\n"
    "1. Cảm xúc chủ đạo của đoạn nhật ký là nhãn nào trong 7 nhãn sau?\n"
    "{label_list}\n"
    "2. Đoạn nhật ký có tự nhiên như do người thật viết không? Trả lời false nếu văn phong "
    "rập khuôn, máy móc, thiếu tự nhiên hoặc lẫn từ, câu tiếng nước ngoài.\n"
    "\n"
    "Chỉ trả lời đúng một dòng JSON, không giải thích:\n"
    '{{"label": "<một trong 7 nhãn>", "natural": true hoặc false}}'
)

_JSON_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)


def build_generation_messages(
    label: str, van_phong: str, do_dai: str, ngu_canh: str
) -> list[dict[str, str]]:
    """
    Build the chat messages asking for one diary entry with the given emotion and axes.

    Args:
        label: Emotion label name (e.g. "Enjoyment")
        van_phong: Writing-style axis value
        do_dai: Length axis value
        ngu_canh: Context axis value

    Returns:
        Chat messages (system + user)
    """
    label_vi, description = LABEL_DESCRIPTIONS[label]
    content = GENERATION_USER_TEMPLATE.format(
        label_vi=label_vi,
        description=description,
        van_phong=van_phong,
        do_dai=do_dai,
        ngu_canh=ngu_canh,
    )
    return [
        {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_audit_messages(text: str) -> list[dict[str, str]]:
    """
    Build the chat messages asking an auditor LLM for the emotion label and naturalness.

    The auditor judges the entry against the same label descriptions the generator was given.

    Args:
        text: Diary entry to audit

    Returns:
        Chat messages (system + user)
    """
    label_list = "\n".join(
        f"- {name}: {vi} ({description})" for name, (vi, description) in LABEL_DESCRIPTIONS.items()
    )
    content = AUDIT_USER_TEMPLATE.format(text=text, label_list=label_list)
    return [
        {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def parse_audit_response(raw: str) -> tuple[str | None, bool | None]:
    """
    Parse the auditor's JSON answer.

    Args:
        raw: Raw auditor output

    Returns:
        (canonical label name or None, natural flag or None) — None where unparseable
    """
    match = _JSON_OBJECT.search(raw)
    if match is None:
        return None, None
    try:
        answer = json.loads(match.group())
    except json.JSONDecodeError:
        return None, None

    label = answer.get("label")
    natural = answer.get("natural")
    return (
        LABEL_BY_LOWERCASE.get(label.strip().lower()) if isinstance(label, str) else None,
        natural if isinstance(natural, bool) else None,
    )
