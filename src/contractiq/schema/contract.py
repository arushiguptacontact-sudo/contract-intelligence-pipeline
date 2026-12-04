"""Output schema for contract extraction.

Two layers:
  * The *wire* models below are what the LLM must emit. They only use JSON-Schema
    features that every structured-output provider supports (no formats, no numeric
    bounds) so the same schema works across OpenRouter providers in strict mode.
  * Pydantic validators on the same models enforce *semantics* the JSON schema can't
    express (ISO dates, coherent present/excerpt pairs, positive durations). A failure
    here triggers the repair loop in extraction/extract.py.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator


class FieldType(str, Enum):
    ENTITY = "entity"
    DATE = "date"
    DURATION = "duration"
    JURISDICTION = "jurisdiction"
    CLAUSE = "clause"


@dataclass(frozen=True)
class FieldSpec:
    key: str           # snake_case attribute name
    cuad: str          # CUAD category name (master_clauses.csv column)
    ftype: FieldType
    description: str


# fmt: off
FIELDS: list[FieldSpec] = [
    FieldSpec("document_name", "Document Name", FieldType.ENTITY, "The title of the contract."),
    FieldSpec("parties", "Parties", FieldType.ENTITY, "Legal names of the parties that signed the contract (not their defined-term nicknames)."),
    FieldSpec("agreement_date", "Agreement Date", FieldType.DATE, "The date the contract was signed/dated."),
    FieldSpec("effective_date", "Effective Date", FieldType.DATE, "The date the contract becomes effective, if stated separately."),
    FieldSpec("expiration_date", "Expiration Date", FieldType.DATE, "The date the initial term expires; 'perpetual' if no fixed end."),
    FieldSpec("renewal_term", "Renewal Term", FieldType.DURATION, "Length of a renewal term after the initial term (e.g. automatic successive 1-year renewals)."),
    FieldSpec("notice_period_to_terminate_renewal", "Notice Period To Terminate Renewal", FieldType.DURATION, "Notice required to terminate/prevent renewal."),
    FieldSpec("governing_law", "Governing Law", FieldType.JURISDICTION, "The state/country whose law governs the contract."),
    FieldSpec("most_favored_nation", "Most Favored Nation", FieldType.CLAUSE, "If a third party gets better terms, this party is entitled to those terms."),
    FieldSpec("competitive_restriction_exception", "Competitive Restriction Exception", FieldType.CLAUSE, "Exceptions or carve-outs to non-compete, exclusivity, or no-solicit clauses."),
    FieldSpec("non_compete", "Non-Compete", FieldType.CLAUSE, "Restriction on a party competing with the counterparty or operating in a market."),
    FieldSpec("exclusivity", "Exclusivity", FieldType.CLAUSE, "Exclusive dealing commitment, or restriction on contracting with others."),
    FieldSpec("no_solicit_of_customers", "No-Solicit Of Customers", FieldType.CLAUSE, "Restriction on soliciting the counterparty's customers."),
    FieldSpec("no_solicit_of_employees", "No-Solicit Of Employees", FieldType.CLAUSE, "Restriction on soliciting or hiring the counterparty's employees."),
    FieldSpec("non_disparagement", "Non-Disparagement", FieldType.CLAUSE, "Requirement not to disparage the counterparty."),
    FieldSpec("termination_for_convenience", "Termination For Convenience", FieldType.CLAUSE, "A party may terminate without cause (solely by giving notice)."),
    FieldSpec("rofr_rofo_rofn", "Rofr/Rofo/Rofn", FieldType.CLAUSE, "Right of first refusal, first offer, or first negotiation."),
    FieldSpec("change_of_control", "Change Of Control", FieldType.CLAUSE, "Rights triggered by a merger, acquisition, or change of control of a party."),
    FieldSpec("anti_assignment", "Anti-Assignment", FieldType.CLAUSE, "Consent or notice required to assign the contract."),
    FieldSpec("revenue_profit_sharing", "Revenue/Profit Sharing", FieldType.CLAUSE, "A party must share revenue or profit with the counterparty."),
    FieldSpec("price_restrictions", "Price Restrictions", FieldType.CLAUSE, "Restriction on raising or lowering prices."),
    FieldSpec("minimum_commitment", "Minimum Commitment", FieldType.CLAUSE, "Minimum order size, purchase amount, or volume commitment."),
    FieldSpec("volume_restriction", "Volume Restriction", FieldType.CLAUSE, "Fee increase or consent requirement if usage exceeds a threshold."),
    FieldSpec("ip_ownership_assignment", "Ip Ownership Assignment", FieldType.CLAUSE, "IP created by one party becomes property of the counterparty."),
    FieldSpec("joint_ip_ownership", "Joint Ip Ownership", FieldType.CLAUSE, "Joint or shared ownership of intellectual property."),
    FieldSpec("license_grant", "License Grant", FieldType.CLAUSE, "A license is granted by one party to the other."),
    FieldSpec("non_transferable_license", "Non-Transferable License", FieldType.CLAUSE, "A license grant that cannot be transferred/sublicensed."),
    FieldSpec("affiliate_license_licensor", "Affiliate License-Licensor", FieldType.CLAUSE, "License grant that includes IP of the licensor's affiliates."),
    FieldSpec("affiliate_license_licensee", "Affiliate License-Licensee", FieldType.CLAUSE, "License grant extends to the licensee's affiliates."),
    FieldSpec("unlimited_all_you_can_eat_license", "Unlimited/All-You-Can-Eat-License", FieldType.CLAUSE, "Unlimited usage license (e.g. 'enterprise', 'unlimited')."),
    FieldSpec("irrevocable_or_perpetual_license", "Irrevocable Or Perpetual License", FieldType.CLAUSE, "License that is irrevocable or perpetual."),
    FieldSpec("source_code_escrow", "Source Code Escrow", FieldType.CLAUSE, "Source code must be deposited with an escrow agent."),
    FieldSpec("post_termination_services", "Post-Termination Services", FieldType.CLAUSE, "Obligations after termination: transition services, wind-down, sell-off rights."),
    FieldSpec("audit_rights", "Audit Rights", FieldType.CLAUSE, "Right to audit books, records, or physical locations."),
    FieldSpec("uncapped_liability", "Uncapped Liability", FieldType.CLAUSE, "Liability is uncapped for certain breaches (e.g. carve-outs from the cap)."),
    FieldSpec("cap_on_liability", "Cap On Liability", FieldType.CLAUSE, "A cap on liability, or a time limit for bringing claims."),
    FieldSpec("liquidated_damages", "Liquidated Damages", FieldType.CLAUSE, "Liquidated damages or termination fees."),
    FieldSpec("warranty_duration", "Warranty Duration", FieldType.CLAUSE, "A stated duration for a warranty."),
    FieldSpec("insurance", "Insurance", FieldType.CLAUSE, "Requirement to maintain insurance."),
    FieldSpec("covenant_not_to_sue", "Covenant Not To Sue", FieldType.CLAUSE, "A party agrees not to contest or sue over the counterparty's IP or claims."),
    FieldSpec("third_party_beneficiary", "Third Party Beneficiary", FieldType.CLAUSE, "A non-party may be a third-party beneficiary."),
]
# fmt: on

FIELDS_BY_KEY = {f.key: f for f in FIELDS}
FIELDS_BY_CUAD = {f.cuad: f for f in FIELDS}

_EXCERPTS_DESC = "Verbatim quotes from the contract supporting the answer (copy exactly, <=400 chars each). Empty if not found."
_DATE_RE = re.compile(r"^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?$")


def _check_excerpts(v: list[str]) -> list[str]:
    return [e.strip() for e in v if e and e.strip()]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClauseField(_Base):
    present: bool = Field(description="True if the contract contains this clause.")
    excerpts: list[str] = Field(description=_EXCERPTS_DESC)

    _clean = field_validator("excerpts")(classmethod(lambda cls, v: _check_excerpts(v)))

    @model_validator(mode="after")
    def _coherent(self):
        if self.present and not self.excerpts:
            raise ValueError("present=true requires at least one verbatim excerpt")
        if not self.present and self.excerpts:
            raise ValueError("present=false must have an empty excerpts list")
        return self


class DateField(_Base):
    value: str | None = Field(
        description="ISO date 'YYYY-MM-DD'; use 'YYYY-MM' or 'YYYY' if only partially known; "
        "'perpetual' if there is no end date (expiration only); null if not stated."
    )
    excerpts: list[str] = Field(description=_EXCERPTS_DESC)

    _clean = field_validator("excerpts")(classmethod(lambda cls, v: _check_excerpts(v)))

    @field_validator("value")
    @classmethod
    def _iso(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if v.lower() == "perpetual":
            return "perpetual"
        m = _DATE_RE.match(v)
        if not m:
            raise ValueError(f"date {v!r} must be YYYY-MM-DD, YYYY-MM, YYYY, 'perpetual' or null")
        y, mo, d = (int(x) if x else None for x in m.groups())
        if mo is not None and not 1 <= mo <= 12:
            raise ValueError(f"invalid month in {v!r}")
        if d is not None and not 1 <= d <= calendar.monthrange(y, mo)[1]:
            raise ValueError(f"invalid day in {v!r}")
        if not 1900 <= y <= 2100:
            raise ValueError(f"implausible year in {v!r}")
        return v


class DurationField(_Base):
    value: float | None = Field(description="Numeric amount, e.g. 1 for '1 year'. null if not stated or perpetual.")
    unit: Literal["days", "weeks", "months", "years", "perpetual"] | None = Field(
        description="Unit of the duration; 'perpetual' for indefinite renewals; null if not stated."
    )
    excerpts: list[str] = Field(description=_EXCERPTS_DESC)

    _clean = field_validator("excerpts")(classmethod(lambda cls, v: _check_excerpts(v)))

    @model_validator(mode="after")
    def _coherent(self):
        if self.unit == "perpetual":
            return self
        if (self.value is None) != (self.unit is None):
            raise ValueError("value and unit must both be set or both be null")
        if self.value is not None and self.value <= 0:
            raise ValueError("duration value must be positive")
        return self


class TextField(_Base):
    value: str | None = Field(description="Normalized answer, or null if not stated.")
    excerpts: list[str] = Field(description=_EXCERPTS_DESC)

    _clean = field_validator("excerpts")(classmethod(lambda cls, v: _check_excerpts(v)))


class PartiesField(_Base):
    names: list[str] = Field(description="Full legal names of each party, one per item.")
    excerpts: list[str] = Field(description=_EXCERPTS_DESC)

    _clean = field_validator("excerpts")(classmethod(lambda cls, v: _check_excerpts(v)))

    @field_validator("names")
    @classmethod
    def _names(cls, v: list[str]) -> list[str]:
        v = [n.strip() for n in v if n and n.strip()]
        if len(v) == 1:
            raise ValueError("a contract has at least two parties; list every party separately")
        return v


_TYPE_TO_MODEL = {
    FieldType.CLAUSE: ClauseField,
    FieldType.DATE: DateField,
    FieldType.DURATION: DurationField,
    FieldType.JURISDICTION: TextField,
}


def _model_for(spec: FieldSpec) -> type[BaseModel]:
    if spec.key == "parties":
        return PartiesField
    if spec.key == "document_name":
        return TextField
    return _TYPE_TO_MODEL[spec.ftype]


ContractExtraction: type[BaseModel] = create_model(  # type: ignore[call-overload]
    "ContractExtraction",
    __base__=_Base,
    **{s.key: (_model_for(s), Field(description=s.description)) for s in FIELDS},
)
ContractExtraction.__doc__ = "Structured record of the 41 CUAD contract fields."


def empty_field(spec: FieldSpec) -> dict:
    """Fallback value used when a field cannot be repaired."""
    m = _model_for(spec)
    if m is ClauseField:
        return {"present": False, "excerpts": []}
    if m is PartiesField:
        return {"names": [], "excerpts": []}
    if m is DurationField:
        return {"value": None, "unit": None, "excerpts": []}
    return {"value": None, "excerpts": []}


def field_model(key: str) -> type[BaseModel]:
    return _model_for(FIELDS_BY_KEY[key])
