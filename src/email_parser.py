"""
Email parser module for the Enron Email Dataset (emails.csv).
Reads raw emails in chunks, parses MIME/RFC2822 headers and bodies safely,
extracts path metadata, normalizes addresses and dates, and writes cleaned_emails.csv.
"""

from __future__ import annotations

import email
import email.header
import email.policy
import email.utils
import hashlib
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

HQ_TZ = ZoneInfo("America/Chicago")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-']+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def decode_mime_header(value: Optional[str]) -> str:
    """Safely decode RFC 2047 MIME-encoded header values into clean single-line text."""
    if not value:
        return ""
    try:
        parts = email.header.decode_header(str(value))
        decoded_chunks: List[str] = []
        for chunk, charset in parts:
            if isinstance(chunk, bytes):
                enc = charset or "utf-8"
                try:
                    decoded_chunks.append(chunk.decode(enc, errors="replace"))
                except LookupError:
                    decoded_chunks.append(chunk.decode("utf-8", errors="replace"))
            else:
                decoded_chunks.append(str(chunk))
        return " ".join("".join(decoded_chunks).split())
    except Exception:
        return " ".join(str(value).split())


def extract_address_list(raw_header: Optional[str]) -> Tuple[List[str], str]:
    """Extract normalized lowercase email addresses from a To/Cc/Bcc header."""
    if not raw_header or not str(raw_header).strip():
        return [], ""
    text = str(raw_header)
    addresses: List[str] = []
    try:
        parsed = email.utils.getaddresses([text])
        for _, addr in parsed:
            addr_clean = addr.strip().lower()
            if "@" in addr_clean and " " not in addr_clean:
                addresses.append(addr_clean)
            elif addr_clean:
                found = EMAIL_RE.findall(addr_clean)
                addresses.extend(x.lower() for x in found)
    except Exception:
        addresses = [x.lower() for x in EMAIL_RE.findall(text)]

    # Preserve order while removing exact address duplicates within same header
    seen = set()
    unique_addrs = []
    for a in addresses:
        if a not in seen:
            seen.add(a)
            unique_addrs.append(a)
    return unique_addrs, ";".join(unique_addrs)


def extract_sender(raw_from: Optional[str]) -> Tuple[str, str]:
    """Extract (sender_name, sender_email) from a From header."""
    if not raw_from or not str(raw_from).strip():
        return "", ""
    decoded = decode_mime_header(raw_from)
    try:
        name, addr = email.utils.parseaddr(decoded)
        addr_clean = addr.strip().lower()
        if "@" not in addr_clean:
            matches = EMAIL_RE.findall(decoded)
            addr_clean = matches[0].lower() if matches else ""
        return name.strip().strip('"').strip("'"), addr_clean
    except Exception:
        matches = EMAIL_RE.findall(decoded)
        return "", matches[0].lower() if matches else ""


def extract_body(msg: email.message.Message) -> str:
    """Safely extract plain-text email body from single-part or multipart messages."""
    try:
        if msg.is_multipart():
            parts: List[str] = []
            for part in msg.walk():
                ctype = part.get_content_type()
                disp = str(part.get("Content-Disposition") or "")
                if ctype == "text/plain" and "attachment" not in disp.lower():
                    payload = part.get_payload(decode=True)
                    if isinstance(payload, bytes):
                        charset = part.get_content_charset() or "utf-8"
                        try:
                            parts.append(payload.decode(charset, errors="replace"))
                        except LookupError:
                            parts.append(payload.decode("utf-8", errors="replace"))
                    elif isinstance(payload, str):
                        parts.append(payload)
            if not parts:
                # Fallback to any text payload
                for part in msg.walk():
                    if part.get_content_maintype() == "text":
                        payload = part.get_payload(decode=False)
                        if isinstance(payload, str):
                            parts.append(payload)
            return "\n".join(parts).strip()
        else:
            payload = msg.get_payload(decode=False)
            if isinstance(payload, bytes):
                charset = msg.get_content_charset() or "utf-8"
                try:
                    return payload.decode(charset, errors="replace").strip()
                except LookupError:
                    return payload.decode("utf-8", errors="replace").strip()
            return str(payload).strip() if payload is not None else ""
    except Exception:
        try:
            raw_payload = msg.get_payload()
            return str(raw_payload).strip() if raw_payload is not None else ""
        except Exception:
            return ""


def parse_email_date(date_raw: Optional[str]) -> Dict[str, object]:
    """Parse RFC 2822 Date header into UTC, header-local, and Enron HQ (America/Chicago) times."""
    result: Dict[str, object] = {
        "date_utc": "",
        "date_hq": "",
        "date_header_local": "",
        "tz_label": "",
        "year": pd.NA,
        "month": pd.NA,
        "day": pd.NA,
        "hour_hq": pd.NA,
        "hour_header": pd.NA,
        "weekday_hq": pd.NA,
        "date_parse_ok": False,
    }
    if not date_raw or not str(date_raw).strip():
        return result

    raw_str = str(date_raw).strip()
    tz_match = re.search(r"\(([^)]+)\)\s*$", raw_str)
    if tz_match:
        result["tz_label"] = tz_match.group(1).strip()

    try:
        dt = email.utils.parsedate_to_datetime(raw_str)
        if dt is None:
            return result
        # Guard against extreme malformed years like year 0001 or 9999
        if dt.year < 1970 or dt.year > 2030:
            return result
        if dt.tzinfo is None:
            # Treat naive datetime conservatively as HQ local time
            dt_hq = dt.replace(tzinfo=HQ_TZ)
            dt_utc = dt_hq.astimezone(ZoneInfo("UTC"))
            dt_header = dt
        else:
            dt_header = dt
            dt_utc = dt.astimezone(ZoneInfo("UTC"))
            dt_hq = dt_utc.astimezone(HQ_TZ)

        result["date_utc"] = dt_utc.strftime("%Y-%m-%d %H:%M:%S")
        result["date_hq"] = dt_hq.strftime("%Y-%m-%d %H:%M:%S")
        result["date_header_local"] = dt_header.strftime("%Y-%m-%d %H:%M:%S")
        result["year"] = int(dt_hq.year)
        result["month"] = int(dt_hq.month)
        result["day"] = int(dt_hq.day)
        result["hour_hq"] = int(dt_hq.hour)
        result["hour_header"] = int(dt_header.hour)
        result["weekday_hq"] = int(dt_hq.weekday())  # 0=Mon .. 6=Sun
        result["date_parse_ok"] = True
        return result
    except Exception:
        return result


def parse_file_path(file_path: Optional[str]) -> Tuple[str, str, str]:
    """Extract (user, top_folder, folder_path) from Enron file path like 'allen-p/_sent_mail/1.'."""
    if not file_path:
        return "", "", ""
    parts = [p for p in str(file_path).strip().split("/") if p]
    user = parts[0] if len(parts) >= 1 else ""
    top_folder = parts[1] if len(parts) >= 2 else ""
    folder_path = "/".join(parts[1:-1]) if len(parts) >= 3 else top_folder
    return user, top_folder, folder_path


def parse_single_message(file_path: str, raw_message: str) -> Dict[str, object]:
    """Parse one raw Enron email row into a flat dictionary of structured fields."""
    user, top_folder, folder_path = parse_file_path(file_path)
    parse_error = False

    try:
        msg = email.message_from_string(raw_message or "", policy=email.policy.compat32)
    except Exception:
        parse_error = True
        msg = email.message.Message()

    message_id = decode_mime_header(msg.get("Message-ID"))
    date_raw = decode_mime_header(msg.get("Date"))
    from_raw = decode_mime_header(msg.get("From"))
    to_raw = decode_mime_header(msg.get("To"))
    cc_raw = decode_mime_header(msg.get("Cc"))
    bcc_raw = decode_mime_header(msg.get("Bcc"))
    subject = decode_mime_header(msg.get("Subject"))

    x_from = decode_mime_header(msg.get("X-From"))
    x_to = decode_mime_header(msg.get("X-To"))
    x_cc = decode_mime_header(msg.get("X-cc"))
    x_bcc = decode_mime_header(msg.get("X-bcc"))
    x_folder = decode_mime_header(msg.get("X-Folder"))
    x_origin = decode_mime_header(msg.get("X-Origin"))

    from_name, from_email = extract_sender(from_raw)
    to_list, to_emails = extract_address_list(to_raw)
    cc_list, cc_emails = extract_address_list(cc_raw)
    bcc_list, bcc_emails = extract_address_list(bcc_raw)

    body = extract_body(msg)
    date_info = parse_email_date(date_raw)

    # Canonical content hash (excludes JavaMail-regenerated Message-ID and folder metadata)
    hash_payload = "\x1f".join([
        from_email or from_raw.lower(),
        to_emails or to_raw.lower(),
        cc_emails or cc_raw.lower(),
        date_raw,
        subject,
        body,
    ])
    content_hash = hashlib.sha256(hash_payload.encode("utf-8", errors="replace")).hexdigest()

    strict_payload = hash_payload + "\x1f" + (bcc_emails or bcc_raw.lower())
    strict_hash = hashlib.sha256(strict_payload.encode("utf-8", errors="replace")).hexdigest()

    body_len = len(body)
    word_count = len(body.split()) if body else 0

    return {
        "file": file_path,
        "user": user,
        "top_folder": top_folder,
        "folder_path": folder_path,
        "message_id": message_id,
        "date_raw": date_raw,
        "date_utc": date_info["date_utc"],
        "date_hq": date_info["date_hq"],
        "date_header_local": date_info["date_header_local"],
        "tz_label": date_info["tz_label"],
        "year": date_info["year"],
        "month": date_info["month"],
        "day": date_info["day"],
        "hour_hq": date_info["hour_hq"],
        "hour_header": date_info["hour_header"],
        "weekday_hq": date_info["weekday_hq"],
        "date_parse_ok": date_info["date_parse_ok"],
        "from_raw": from_raw,
        "from_name": from_name,
        "from_email": from_email,
        "to_raw": to_raw,
        "to_emails": to_emails,
        "to_count": len(to_list),
        "cc_raw": cc_raw,
        "cc_emails": cc_emails,
        "cc_count": len(cc_list),
        "bcc_raw": bcc_raw,
        "bcc_emails": bcc_emails,
        "bcc_count": len(bcc_list),
        "recipient_count": len(to_list) + len(cc_list) + len(bcc_list),
        "subject": subject,
        "x_from": x_from,
        "x_to": x_to,
        "x_cc": x_cc,
        "x_bcc": x_bcc,
        "x_folder": x_folder,
        "x_origin": x_origin,
        "body": body,
        "body_length": body_len,
        "word_count": word_count,
        "missing_to": len(to_raw.strip()) == 0,
        "missing_subject": len(subject.strip()) == 0,
        "missing_body": body_len == 0,
        "content_hash": content_hash,
        "strict_hash": strict_hash,
        "parse_error": parse_error,
    }


def parse_dataset(
    input_csv: str | Path,
    output_csv: str | Path,
    chunksize: int = 50000,
    max_rows: Optional[int] = None,
) -> Dict[str, int]:
    """Stream-parse emails.csv in chunks and write cleaned_emails.csv."""
    input_csv = Path(input_csv)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if output_csv.exists():
        output_csv.unlink()

    total_rows = 0
    parse_errors = 0
    date_ok_count = 0
    first_chunk = True

    reader = pd.read_csv(
        input_csv,
        chunksize=chunksize,
        dtype={"file": str, "message": str},
        keep_default_na=False,
    )

    for chunk_idx, chunk in enumerate(reader, start=1):
        if max_rows is not None and total_rows >= max_rows:
            break
        if max_rows is not None and total_rows + len(chunk) > max_rows:
            chunk = chunk.iloc[: max_rows - total_rows]

        records = [
            parse_single_message(f, m)
            for f, m in zip(chunk["file"].tolist(), chunk["message"].tolist())
        ]
        out_df = pd.DataFrame(records)
        # Add derived date_in_range flag (1999-2002)
        yr = pd.to_numeric(out_df["year"], errors="coerce")
        out_df["date_in_1999_2002"] = yr.between(1999, 2002, inclusive="both").fillna(False)

        total_rows += len(out_df)
        parse_errors += int(out_df["parse_error"].sum())
        date_ok_count += int(out_df["date_parse_ok"].sum())

        out_df.to_csv(
            output_csv,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
            encoding="utf-8",
        )
        first_chunk = False
        print(f"Processed chunk {chunk_idx}: cumulative rows = {total_rows:,}")

    return {
        "total_rows": total_rows,
        "parse_errors": parse_errors,
        "date_parse_ok": date_ok_count,
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    raw_path = base / "data" / "emails.csv"
    clean_path = base / "data" / "cleaned_emails.csv"
    stats = parse_dataset(raw_path, clean_path)
    print("Parsing completed:", stats)
