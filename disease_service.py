import logging
import os
import xml.etree.ElementTree as ET
from fastapi import APIRouter
import httpx

from config import settings

router = APIRouter()
logger = logging.getLogger("disease_service")

# ==============================
# CONFIG
# ==============================

ICD_XML_PATH       = settings.icd_xml_path
SNOWSTORM_FHIR_URL = "https://r4.ontoserver.csiro.au/fhir/ValueSet/$expand"

# ==============================
# LOAD ICD DATA INTO MEMORY
# ==============================

ICD_DISEASES: list[dict] = []


def load_icd_data() -> None:
    global ICD_DISEASES

    if not os.path.exists(ICD_XML_PATH):
        logger.warning("ICD XML file not found at '%s' — autocomplete will be empty.", ICD_XML_PATH)
        return

    logger.info("Loading ICD-10 XML dataset from '%s'...", ICD_XML_PATH)
    try:
        tree = ET.parse(ICD_XML_PATH)
        root = tree.getroot()

        for cls in root.findall(".//Class"):
            code = cls.get("code")
            title_elem = cls.find("Rubric/Label")
            if title_elem is not None and title_elem.text:
                ICD_DISEASES.append({"code": code, "name": title_elem.text.strip()})

        logger.info("Loaded %d ICD-10 diseases.", len(ICD_DISEASES))
    except Exception as exc:
        logger.error("Failed to parse ICD XML: %s", exc, exc_info=True)


load_icd_data()

# ==============================
# SNOMED FETCH FUNCTION (async)
# ==============================

async def get_snomed_code(term: str) -> dict | None:
    params = {
        "url":    "http://snomed.info/sct?fhir_vs",
        "filter": term,
        "count":  1,
    }
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(
                SNOWSTORM_FHIR_URL,
                params=params,
                headers={"Accept": "application/json"},
            )
        response.raise_for_status()
        data = response.json()
        if "expansion" in data and "contains" in data["expansion"]:
            concept = data["expansion"]["contains"][0]
            return {"code": concept["code"], "display": concept["display"]}
    except Exception as exc:
        logger.warning("SNOMED API error for term '%s': %s", term, exc)
    return None

# ==============================
# AUTOCOMPLETE ENDPOINT
# ==============================

@router.get("/autocomplete_disease")
async def autocomplete_disease(query: str):
    query = query.lower().strip()
    if not query or len(query) < 2:
        return []

    results = []
    for disease in ICD_DISEASES:
        if query in disease["name"].lower():
            results.append(disease)
        if len(results) >= 100:
            break
    return results


# ==============================
# GET SNOMED FOR SELECTED ICD
# ==============================

@router.get("/get_snomed")
async def get_snomed(term: str):
    snomed = await get_snomed_code(term)
    if snomed:
        return snomed
    return {"code": None, "display": None}
