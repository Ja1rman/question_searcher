import re


def clean_text(
    text: str,
    is_formated_message: bool = True,
    header_regex: list[str] = ["вопрос**"],
    footer_regex: list[str] = [],
) -> str:
    text = text.lower()
    if is_formated_message:
        text = remove_header(text, header_regex)
        if len(text) < 20:
            return ""
        text = remove_footer(text, footer_regex)
    text = remove_empty_lines(text)
    text = text.replace("**", "")
    text = text.replace("https://", "")
    text = text.replace("http://", "")
    text = text.replace(
        "заказывался ли доступ через sd? если да, укажи номер sd.",
        "",
    )
    text = re.sub(r"\b@\w+", "", text)
    return text


def remove_header(text: str, regex: list[str]):
    if len(regex) == 0:
        return text
    for keyword in regex:
        index = text.find(keyword.lower())
        if index != -1:
            text = text[index:]
            index = text.find("\n")
            text = text[index:].strip()
            if text.startswith("от пользователя @"):
                return remove_header(text, regex)
            return text
    return ""


def remove_footer(text: str, regex: list[str]):
    for keyword in regex:
        index = text.find(keyword.lower())
        if index != -1:
            text = text[:index]
            return text
    return text


def remove_empty_lines(text):
    lines = text.splitlines()
    result = []
    for i in range(len(lines)):
        if "_left empty_" in lines[i] or "_осталось пустым_" in lines[i]:
            if len(result) > 0:
                result.pop()
        elif len(lines[i]) < 5 and len(result) > 0 and "**" in result[-1]:
            result.pop()
        else:
            result.append(lines[i])
    return "\n".join(result)


def get_text_from_post(post: dict) -> str:
    message = post.get("message", "").strip()
    attachments = post.get("props", {}).get("attachments", []) or []
    for attachment in attachments:
        title = attachment.get("title", "")
        text = attachment.get("text", "")
        message += f"\n{title} {text}"
        fields = attachment.get("fields", []) or []
        for field in fields:
            field_title = field.get("title", "")
            field_value = field.get("value", "")
            message += f"\n{field_title} {field_value}"
    return message
