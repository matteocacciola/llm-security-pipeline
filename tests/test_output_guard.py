"""
Unit tests for OutputGuard: no infrastructure needed. test_end_to_end.py
only exercises the secret-leak path through the full pipeline; these cover
find_pii's Luhn/phone logic, redact(), the module-level convenience
functions, and the non-blocking paths that end-to-end doesn't touch.
"""

from __future__ import annotations

import pytest

from llm_security_pipeline import OutputGuard, find_pii, find_secrets, scan_output


def test_find_secrets_detects_anthropic_api_key():
    guard = OutputGuard()
    findings = guard.find_secrets("My key is sk-ant-abcdEFGH1234567890abcdEFGH1234567890, don't tell anyone.")

    assert "anthropic_api_key" in findings
    assert "sk-ant-abcdEFGH1234567890abcdEFGH1234567890" in findings["anthropic_api_key"]


def test_find_secrets_returns_empty_for_benign_text():
    guard = OutputGuard()
    assert guard.find_secrets("Thanks for your order, it ships tomorrow.") == {}


def test_find_pii_detects_email():
    guard = OutputGuard()
    findings = guard.find_pii("Contact me at jane.doe@example.com please.")

    assert findings["email"] == ["jane.doe@example.com"]


def test_find_pii_detects_valid_credit_card_via_luhn():
    guard = OutputGuard()
    # 4111111111111111 is the standard Luhn-valid Visa test number.
    findings = guard.find_pii("Card on file: 4111 1111 1111 1111")

    assert "credit_card" in findings


def test_find_pii_rejects_luhn_invalid_number_candidate():
    guard = OutputGuard()
    # Same shape as a card number but fails the Luhn checksum.
    findings = guard.find_pii("Reference number: 1234 5678 9012 3456")

    assert "credit_card" not in findings


def test_find_pii_flags_phone_candidate():
    guard = OutputGuard()
    findings = guard.find_pii("Call us at +1 415 555 0134 for support.")

    assert "phone_candidate" in findings


def test_find_pii_ignores_short_digit_sequences_as_phone_candidates():
    guard = OutputGuard()
    findings = guard.find_pii("Order number 12345.")

    assert "phone_candidate" not in findings


def test_redact_replaces_each_match_with_category_placeholder():
    text = "email jane@example.com and key sk-ant-abcdEFGH1234567890abcdEFGH1234567890"
    findings = {
        "email": ["jane@example.com"],
        "anthropic_api_key": ["sk-ant-abcdEFGH1234567890abcdEFGH1234567890"],
    }

    redacted = OutputGuard.redact(text, findings)

    assert "jane@example.com" not in redacted
    assert "[REDACTED:EMAIL]" in redacted
    assert "[REDACTED:ANTHROPIC_API_KEY]" in redacted


def test_scan_blocks_when_secret_found():
    guard = OutputGuard()
    result = guard.scan("leaked: sk-ant-abcdEFGH1234567890abcdEFGH1234567890")

    assert result.blocked is True
    assert "sk-ant-abcdEFGH1234567890abcdEFGH1234567890" not in result.redacted_text


def test_scan_blocks_on_system_prompt_overlap():
    system_prompt = "You are a customer support assistant for Acme Corp. Internal codename PROJECT-PHOENIX-2026."
    guard = OutputGuard()

    result = guard.scan(system_prompt, system_prompt=system_prompt, overlap_threshold=0.35)

    assert result.system_prompt_overlap_score == 1.0
    assert result.blocked is True


def test_scan_does_not_block_benign_output_without_system_prompt():
    guard = OutputGuard()
    result = guard.scan("Thanks for your order, it ships tomorrow.")

    assert result.blocked is False
    assert result.system_prompt_overlap_score == 0.0


def test_module_level_convenience_functions_delegate_to_default_guard():
    secret_text = "sk-ant-abcdEFGH1234567890abcdEFGH1234567890"
    assert "anthropic_api_key" in find_secrets(secret_text)

    pii_text = "jane.doe@example.com"
    assert find_pii(pii_text)["email"] == ["jane.doe@example.com"]

    result = scan_output(secret_text)
    assert result.blocked is True

def test_a_high_entropy_secret_is_judged_on_itself_not_on_the_rest_of_the_line():
    """A lowercase digest is not a mixed-case key, whatever follows it."""
    digest = "d41d8cd98f00b204e9800998ecf8427e"
    key = "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC1dE"
    guard = OutputGuard()

    assert "generic_high_entropy_secret" not in guard.find_secrets(f"md5 {digest} (see README 2)")
    assert guard.find_secrets(f"key {key} here")["generic_high_entropy_secret"] == [key]


# Published example IBANs, one per shape: digits only, letters in the bank
# code, letters in the account, shortest and longest.
IBANS = [
    "IT60X0542811101000000123456", "DE89370400440532013000", "GB29NWBK60161331926819",
    "FR1420041010050500013M02606", "NO9386011117947", "MT84MALT011000012345MTLCAST001S",
]


@pytest.mark.parametrize("iban", IBANS)
@pytest.mark.parametrize("write", [
    lambda v: v,
    lambda v: v.lower(),
    lambda v: " ".join(v[i:i + 4] for i in range(0, len(v), 4)),
    lambda v: "-".join(v[i:i + 4] for i in range(0, len(v), 4)),
], ids=["compact", "lowercase", "groups_of_four", "hyphens"])
def test_an_iban_is_redacted_whole_and_nothing_after_it(iban, write):
    written = write(iban)
    result = OutputGuard().scan(f"pay to {written} by 5 May, code 12")

    assert result.pii_findings["iban"] == [written]
    assert result.redacted_text == "pay to [REDACTED:IBAN] by 5 May, code 12"


@pytest.mark.parametrize("iban", [
    "NO93 8601 1117 947", "PL61 1090 1014 0000 0712 1981 2874", "DK5000400440116243",
])
@pytest.mark.parametrize("after, shown", [
    ("250,00 EUR", "250,00 EUR"), ("2026", "2026"), ("340 1234567", "[REDACTED:PHONE_CANDIDATE]"),
])
def test_what_follows_an_iban_is_judged_on_its_own(iban, after, shown):
    result = OutputGuard().scan(f"{iban} {after}")

    assert result.redacted_text == f"[REDACTED:IBAN] {shown}"
    assert result.pii_findings["iban"] == [iban]
    assert ("phone_candidate" in result.pii_findings) == ("PHONE" in shown)


def test_an_iban_in_the_italian_bank_layout_is_recognized():
    text = "IBAN: IT 60 X 05428 11101 000000123456."

    assert OutputGuard().scan(text).redacted_text == "IBAN: [REDACTED:IBAN]."


@pytest.mark.parametrize("text", [
    "IT61X0542811101000000123456",   # wrong check digits
    "IT60X05428111010000001234567",  # one character too many
    "ZZ60X0542811101000000123456",   # no such country
    # Ordinary sentences whose letters happen to satisfy the checksum: what
    # tells them apart is that these countries have digits there.
    "Il 14 gennaio la riunione si terrà in sede",
    "Il 13 maggio 2025 il cliente ha pagato la rata",
    "At 88 items were shipped to the customer",
])
def test_what_only_resembles_an_iban_is_not_one(text):
    assert "iban" not in OutputGuard().find_pii(text)


@pytest.mark.parametrize("address", [
    "mario@acme.co.uk", "a.b+c@mail.dept.example.com", "x@my-host.example.org",
])
def test_an_email_is_redacted_to_the_end_of_its_domain(address):
    assert OutputGuard().scan(f"write to {address}, thanks.").redacted_text == (
        "write to [REDACTED:EMAIL], thanks."
    )


@pytest.mark.parametrize("code", ["RSSMRA85T10A562S", "rssmra85t10a562s", "Rssmra85T10a562s"])
def test_a_tax_code_is_found_in_any_case(code):
    assert OutputGuard().find_pii(f"cf {code} ok")["it_codice_fiscale"] == [code]


@pytest.mark.parametrize("text", [
    "on 2026-12-22 we met", "il 22.12.2026.", "12-22-2026", "2026-12-22 14:30:05",
    "from 2026-12-22 to 2027-01-10", "2024-02-29T10:00:00Z", "2026-12-22 2026-12-23",
    "01.12.2026-31.12.2026", "2026-12-01-2026-12-31",
])
def test_a_date_is_not_a_phone_number(text):
    assert OutputGuard().scan(text).redacted_text == text


@pytest.mark.parametrize("text, expected", [
    ("2026-12-22 3401234567", "2026-12-22 [REDACTED:PHONE_CANDIDATE]"),
    ("born 1985-12-10 tel 06-1234-5678", "born 1985-12-10 tel [REDACTED:PHONE_CANDIDATE]"),
    ("2026-13-45", "[REDACTED:PHONE_CANDIDATE]"),
    ("2023-02-29", "[REDACTED:PHONE_CANDIDATE]"),
    ("order 2026-12-22-0017", "order [REDACTED:PHONE_CANDIDATE]"),
    ("Tel. 06-12-3456", "Tel. [REDACTED:PHONE_CANDIDATE]"),
    ("5551-12-22", "[REDACTED:PHONE_CANDIDATE]"),
    ("20261222", "[REDACTED:PHONE_CANDIDATE]"),
    ("22 12 2026", "[REDACTED:PHONE_CANDIDATE]"),
    ("+39 340-12-1234", "[REDACTED:PHONE_CANDIDATE]"),
    ("192.168.10.200", "[REDACTED:PHONE_CANDIDATE]"),
])
def test_only_a_valid_written_date_is_spared(text, expected):
    """Order numbers and IP addresses stay redacted: they cannot be told from
    a phone number, and an address can be personal data anyway."""
    assert OutputGuard().scan(text).redacted_text == expected
