from pathlib import Path

import pytest

from contractiq.data.cuad import CuadDoc


@pytest.fixture
def doc() -> CuadDoc:
    return CuadDoc(
        doc_id="toy",
        filename="toy.pdf",
        pdf_path=Path("toy.pdf"),
        contract_type="License",
        spans={
            "Document Name": ["SOFTWARE LICENSE AGREEMENT"],
            "Parties": ["Acme Corp.", "Beta LLC"],
            "Agreement Date": ["May 8, 2014"],
            "Governing Law": ["governed by the laws of the State of New York"],
            "Renewal Term": ["renew for successive one (1) year terms"],
            "Anti-Assignment": ["Licensee may not assign this Agreement without consent."],
            "Audit Rights": [],
        },
        answers={
            "Document Name": "SOFTWARE LICENSE AGREEMENT",
            "Parties": 'Acme Corp. ("Licensor"); Beta LLC ("Licensee")',
            "Agreement Date": "5/8/14",
            "Governing Law": "New York",
            "Renewal Term": "successive 1 year",
            "Anti-Assignment": "Yes",
            "Audit Rights": "No",
        },
    )
