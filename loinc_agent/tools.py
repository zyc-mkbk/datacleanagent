"""Host-only LOINC authentication, response parsing and post-run checks."""

import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parent
ACCOUNT = ROOT / ".local" / "username"
SERVICE = "v2-clean.loinc-agent"


def login():
    """Have macOS itself prompt for the password. Never pass it on the command line."""
    if sys.platform != "darwin" or not sys.stdin.isatty():
        raise SystemExit("请在 Mac 的交互式终端中运行，或设置 LOINC_USERNAME 和 LOINC_PASSWORD。")
    username = input("LOINC 用户名（登录名）> ").strip()
    if not username or ":" in username:
        raise SystemExit("请填写有效的 LOINC 登录名。")
    print("请在系统提示下输入 LOINC 密码并确认。输入时不显示字符。")
    result = subprocess.run(["/usr/bin/security", "add-generic-password", "-a", username,
                             "-s", SERVICE, "-U", "-w"])
    if result.returncode:
        raise SystemExit("未能写入钥匙串。")
    ACCOUNT.parent.mkdir(mode=0o700, exist_ok=True)
    ACCOUNT.write_text(username, encoding="utf-8")
    ACCOUNT.chmod(0o600)
    print("已配置本机钥匙串，尚未验证 LOINC API 身份。")


def credentials():
    user, password = os.getenv("LOINC_USERNAME"), os.getenv("LOINC_PASSWORD")
    if not user and not password and ACCOUNT.is_file() and sys.platform == "darwin":
        user = ACCOUNT.read_text(encoding="utf-8").strip()
        result = subprocess.run(["/usr/bin/security", "find-generic-password", "-a", user,
                                 "-s", SERVICE, "-w"], capture_output=True, text=True)
        if not result.returncode:
            password = result.stdout.rstrip("\n")
    if not user or not password:
        raise SystemExit("缺少 LOINC 凭据。请在终端运行 python loinc_agent/tools.py login。")
    return user, password


SEARCH = "https://loinc.regenstrief.org/searchapi/loincs"
LOOKUP = "https://fhir.loinc.org/CodeSystem/$lookup"
CODE = re.compile(r"[0-9]{1,8}-[0-9]")
AXES = {"COMPONENT", "PROPERTY", "TIME_ASPCT", "SYSTEM", "SCALE_TYP", "METHOD_TYP", "STATUS"}


class LookupErrorLOINC(Exception):
    """Only short, credential-free failure identifiers belong in reports."""


def candidates(data):
    rows = data.get("Results", data.get("results")) if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise LookupErrorLOINC("search_schema")
    found = {}
    for row in rows:
        if not isinstance(row, dict):
            raise LookupErrorLOINC("search_row")
        row = {key.upper(): value for key, value in row.items()}
        code = str(row.get("LOINC_NUM", ""))
        name = row.get("LONG_COMMON_NAME") or row.get("DISPLAYNAME") or row.get("SHORTNAME")
        if not CODE.fullmatch(code) or not isinstance(name, str) or not name.strip():
            raise LookupErrorLOINC("search_candidate")
        found.setdefault(code, {"code": code, "name": name, "status": row.get("STATUS", "")})
    return list(found.values())


def _value(part):
    value = next((v for k, v in part.items() if k.startswith("value")), "")
    if isinstance(value, dict):
        return value.get("display") or value.get("code", "")
    return str(value)


def definition(data, code):
    if not isinstance(data, dict) or data.get("resourceType") != "Parameters":
        raise LookupErrorLOINC("lookup_schema")
    info = {"code": code}
    for field in data.get("parameter", []):
        key = field["name"]
        if key in {"display", "version", "inactive", "code"}:
            info[key] = _value(field)
        if key == "property":
            pair = {p["name"]: _value(p) for p in field.get("part", [])}
            prop = pair.get("code", "").upper()
            if prop in AXES:
                info[prop] = pair.get("value", "")
    if info["code"] != code or not info.get("display"):
        raise LookupErrorLOINC("lookup_mismatch")
    return info


class Loinc:
    """Cache official responses only in this run. Never follow authenticated redirects."""

    def __init__(self, client, version=None):
        self.client = client
        self.cache = {}
        self.version = version
        self.events = []

    async def query(self, action, term):
        import httpx

        search = action == "search"
        if search:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 ()/.,+%'-]{0,78}", term):
                raise LookupErrorLOINC("unsafe_term")
            params = {"query": term, "rows": 15, "offset": 0, "sortorder": "COMMON_TEST_RANK asc"}
        elif action == "lookup" and CODE.fullmatch(term):
            params = {"system": "http://loinc.org", "code": term}
            if self.version:
                params["version"] = self.version
        else:
            raise LookupErrorLOINC("invalid_code")
        key = (action, term)
        event = {"action": action, "term": term, "cache": key in self.cache,
                 "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.events.append(event)
        if key in self.cache:
            return self.cache[key]
        start = monotonic()
        try:
            accept = "application/json" if search else "application/fhir+json"
            response = await self.client.get(SEARCH if search else LOOKUP, params=params,
                                             headers={"Accept": accept})
            event["http"] = response.status_code
            if response.status_code != 200:
                raise LookupErrorLOINC(f"{action}_http_{response.status_code}")
            data = response.json()
            result = candidates(data) if search else definition(data, term)
            if search:
                summary = data.get("ResponseSummary", {})
                event.update(version=summary.get("LoincVersion"), total=summary.get("RecordsFound"))
            version = event.get("version") if search else result.get("version")
            if not version or (self.version and version != self.version):
                raise LookupErrorLOINC(f"{action}_version_missing_or_changed")
            self.version = version
            self.cache[key] = result
            return result
        except httpx.TimeoutException:
            raise LookupErrorLOINC(f"{action}_timeout") from None
        except httpx.HTTPError:
            raise LookupErrorLOINC(f"{action}_transport") from None
        except (ValueError, KeyError, TypeError, AttributeError):
            raise LookupErrorLOINC(f"{action}_malformed_response") from None
        finally:
            event["seconds"] = round(monotonic() - start, 3)


if __name__ == "__main__":
    if sys.argv[1:] != ["login"]:
        raise SystemExit("用法：python loinc_agent/tools.py login")
    login()
