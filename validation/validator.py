import  re, datetime
REQUIRED_FIELDS = ["name", "id_number", "date_of_birth", "expiry_date"]
ID_PATTERN = re.compile(r"^SYNTH-[0-9]{4}$")
ISO_DATE   = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
TODAY = datetime.date(2026, 11, 25)


def clean_text(value):
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    return value or None
def is_valid_id_number(value):
    value = clean_text(value)
    return value is not None and ID_PATTERN.fullmatch(value) is not None

def parse_date(value):
    value = clean_text(value)
    if value is None:
        return None, "missing"
    m = ISO_DATE.match(value)
    if not m:
        return None, "bad_format"
    try:
        return datetime.date(int(m[1]), int(m[2]), int(m[3])), None
    except ValueError:
        return None, "invalid_date"

def validate_record(record, today=None):
    if today is None:
        today = datetime.date.today()
    flags = []
    clean = {f: clean_text(record.get(f)) for f in REQUIRED_FIELDS}

    if clean["name"] is None:
        flags.append("name_missing")
    if clean["id_number"] is None:
        flags.append("id_number_missing")
    elif not is_valid_id_number(clean["id_number"]):
        flags.append("id_number_bad_format")

    dob, dob_err = parse_date(clean["date_of_birth"])
    exp, exp_err = parse_date(clean["expiry_date"])
    if dob_err:
        flags.append(f"date_of_birth_{dob_err}")
    if exp_err:
        flags.append(f"expiry_date_{exp_err}")

    # root-cause flag only
    if dob and dob > today:
        flags.append("date_of_birth_in_future")
    elif dob and exp and exp < dob:
        flags.append("expiry_before_birth")
    elif exp and exp < today:
        flags.append("card_expired")

    return {"clean": clean, "flags": flags, "status": "review" if flags else "pass"}