"""Form 8-K item codes, official titles, and the event_type slug asofkit assigns to each.

Titles are copied from the SEC's Form 8-K (form revision "SEC 873 (02-25)",
https://www.sec.gov/files/form8-k.pdf), retrieved 2026-12-08. See docs/VERIFICATION.md.
"""

from __future__ import annotations

ITEM_TITLES: dict[str, str] = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership",
    "1.04": "Mine Safety - Reporting of Shutdowns and Patterns of Violations",
    "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition",
    "2.03": (
        "Creation of a Direct Financial Obligation or an Obligation under an "
        "Off-Balance Sheet Arrangement of a Registrant"
    ),
    "2.04": (
        "Triggering Events That Accelerate or Increase a Direct Financial Obligation or "
        "an Obligation under an Off-Balance Sheet Arrangement"
    ),
    "2.05": "Costs Associated with Exit or Disposal Activities",
    "2.06": "Material Impairments",
    "3.01": (
        "Notice of Delisting or Failure to Satisfy a Continued Listing Rule or Standard; "
        "Transfer of Listing"
    ),
    "3.02": "Unregistered Sales of Equity Securities",
    "3.03": "Material Modification to Rights of Security Holders",
    "4.01": "Changes in Registrant's Certifying Accountant",
    "4.02": (
        "Non-Reliance on Previously Issued Financial Statements or a Related Audit Report "
        "or Completed Interim Review"
    ),
    "5.01": "Changes in Control of Registrant",
    "5.02": (
        "Departure of Directors or Certain Officers; Election of Directors; Appointment of "
        "Certain Officers; Compensatory Arrangements of Certain Officers"
    ),
    "5.03": "Amendments to Articles of Incorporation or Bylaws; Change in Fiscal Year",
    "5.04": "Temporary Suspension of Trading Under Registrant's Employee Benefit Plans",
    "5.05": (
        "Amendments to the Registrant's Code of Ethics, or Waiver of a Provision of the "
        "Code of Ethics"
    ),
    "5.06": "Change in Shell Company Status",
    "5.07": "Submission of Matters to a Vote of Security Holders",
    "5.08": "Shareholder Director Nominations",
    "6.01": "ABS Informational and Computational Material",
    "6.02": "Change of Servicer or Trustee",
    "6.03": "Change in Credit Enhancement or Other External Support",
    "6.04": "Failure to Make a Required Distribution",
    "6.05": "Securities Act Updating Disclosure",
    "6.06": "Static Pool",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
    "9.01": "Financial Statements and Exhibits",
}

# Note: the official 1.04 title uses a dash character that this repository does not allow in
# text files; it is written here with a hyphen. The 4.01, 5.04 and 5.05 titles use a curly
# apostrophe in the PDF and a straight one here.

EVENT_TYPES: dict[str, str] = {
    "1.01": "material_agreement",
    "1.02": "material_agreement_terminated",
    "1.03": "bankruptcy_or_receivership",
    "1.04": "mine_safety",
    "1.05": "cybersecurity_incident",
    "2.01": "acquisition_or_disposition_completed",
    "2.02": "results_of_operations",
    "2.03": "direct_financial_obligation",
    "2.04": "financial_obligation_triggered",
    "2.05": "exit_or_disposal_costs",
    "2.06": "material_impairment",
    "3.01": "delisting_notice",
    "3.02": "unregistered_equity_sale",
    "3.03": "security_holder_rights_modified",
    "4.01": "auditor_change",
    "4.02": "financial_statement_non_reliance",
    "5.01": "change_in_control",
    "5.02": "officer_or_director_change",
    "5.03": "charter_bylaw_or_fiscal_year_change",
    "5.04": "benefit_plan_trading_suspension",
    "5.05": "code_of_ethics_change",
    "5.06": "shell_status_change",
    "5.07": "shareholder_vote",
    "5.08": "shareholder_director_nominations",
    "6.01": "abs_informational_material",
    "6.02": "abs_servicer_or_trustee_change",
    "6.03": "abs_credit_enhancement_change",
    "6.04": "abs_distribution_failure",
    "6.05": "abs_securities_act_update",
    "6.06": "abs_static_pool",
    "7.01": "regulation_fd_disclosure",
    "8.01": "other_events",
    "9.01": "financial_statements_and_exhibits",
}

UNRECOGNIZED_ITEM = "8k_item_unrecognized"
ITEMS_NOT_LISTED = "8k_items_not_listed"


def event_type_for(item_code: str | None) -> str:
    if not item_code:
        return ITEMS_NOT_LISTED
    return EVENT_TYPES.get(item_code, UNRECOGNIZED_ITEM)


def split_items(items: str | None) -> list[str]:
    """'2.02,9.01' -> ['2.02', '9.01'] with order kept and duplicates removed."""
    if not items:
        return []
    out: list[str] = []
    for part in str(items).split(","):
        code = part.strip()
        if code and code not in out:
            out.append(code)
    return out
