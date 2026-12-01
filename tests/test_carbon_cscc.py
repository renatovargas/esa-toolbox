"""Valuation of carbon sequestration at country-level social costs of carbon."""
import openpyxl
import polars as pl
import pytest

from typer.testing import CliRunner

from esa_toolbox.cli import _services
from esa_toolbox.core import KNOWN_SERVICES, OPT_IN, SERVICES, Context, Settings, read_param, service_module
from esa_toolbox.data import fetch
from esa_toolbox.data.catalog import Dataset
from esa_toolbox.services.carbon_cscc import tables
from esa_toolbox.workbook import Workbook


def test_service_is_opt_in():
    assert "carbon_cscc" in OPT_IN and "carbon_cscc" not in SERVICES
    assert KNOWN_SERVICES.index("carbon_cscc") > KNOWN_SERVICES.index("carbon")
    assert _services(None) == ["pollination", "wood", "carbon"]
    assert _services(["carbon_cscc"]) == ["carbon_cscc"]
    assert service_module("carbon_cscc").TITLE.startswith("Carbon sequestration")


def test_fetch_with_no_names_leaves_the_opt_in_input_out(tmp_path, monkeypatch):
    from esa_toolbox.cli import app

    monkeypatch.chdir(tmp_path)
    default = CliRunner().invoke(app, ["fetch", "--dry-run"]).output
    named = CliRunner().invoke(app, ["fetch", "carbon_cscc", "--dry-run"]).output
    assert "cscc:" not in default and "eurostat_hicp" in default
    assert "cscc:" in named


def test_every_member_state_has_an_iso3_code():
    t = read_param("eu27_countries.csv")
    assert t.height == 27 and t["iso3"].n_unique() == 27 and t["iso3"].str.len_chars().eq(3).all()
    assert dict(t.select("geo", "iso3").iter_rows())["EL"] == "GRC"


def test_conversion_factor():
    assert tables.USD2005_TO_EUR2023 == pytest.approx(304.70 / 195.30 / 1.0813)
    assert 1.44 < tables.USD2005_TO_EUR2023 < 1.45


def test_workbook_table_has_no_total_row(tmp_path):
    wb = Workbook(tmp_path / "w.xlsx", "Heading")
    wb.table("Prices", "Title", "Note", pl.DataFrame({"Code": ["AT", "MT"], "Country": ["Austria", "Malta"],
                                                      "Median": [-1.5, None]}))
    wb.close()
    ws = openpyxl.load_workbook(tmp_path / "w.xlsx")["Prices"]
    assert ws["A5"].value == "Code" and ws["C6"].value == -1.5 and ws["C7"].value is None and ws["A8"].value is None


def test_fetch_keeps_the_reference_case(tmp_path, monkeypatch):
    rows = ("run,dmgfuncpar,climate,SSP,RCP,N,ISO3,prtp,eta,dr,16.7%,50%,83.3%\n"
            "bhm_sr,bootstrap,uncertain,SSP2,rcp60,1000,DEU,2,1p5,NA,-8,-5,-1\n"
            "bhm_sr,bootstrap,uncertain,SSP2,rcp60,1000,WLD,2,1p5,NA,177,417,806\n"
            "bhm_sr,bootstrap,uncertain,SSP2,rcp60,1000,DEU,NA,NA,3,1,2,3\n"
            "bhm_lr,bootstrap,uncertain,SSP2,rcp60,1000,DEU,2,1p5,NA,9,9,9\n"
            "bhm_lr,bootstrap,uncertain,SSP2,rcp45,1000,DEU,NA,NA,3,2,12,18\n"
            "bhm_lr,bootstrap,uncertain,SSP2,rcp45,1000,WLD,NA,NA,3,315,820,1080\n"
            "bhm_lr,bootstrap,uncertain,SSP2,rcp45,1000,DEU,2,1p5,NA,7,7,7\n")

    def fake_get(url, dest, log=print, timeout=0):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rows)
        return dest

    monkeypatch.setattr(fetch, "_get", fake_get)
    d = Dataset("cscc", "t", "p", "s", "cscc", ("cscc/cscc_reference_case.parquet",), ("carbon_cscc",))
    fetch.fetch_cscc(d, tmp_path, log=lambda *_: None)
    t = pl.read_parquet(tmp_path / "cscc" / "cscc_reference_case.parquet")
    assert t["iso3"].to_list() == ["DEU", "WLD"] and t["cscc_median"].to_list() == [-5.0, 417.0]
    f = pl.read_parquet(tmp_path / "cscc" / "cscc_fixed_discount.parquet")
    assert f["iso3"].to_list() == ["DEU", "WLD"] and f["cscc_median"].to_list() == [12.0, 820.0]
    assert not (tmp_path / "cscc" / "_download").exists()


def test_valuation_needs_the_carbon_accounts(tmp_path):
    ctx = Context("carbon_cscc", Settings.load(tmp_path / "none.toml", store=tmp_path, work=tmp_path, outputs=tmp_path))
    with pytest.raises(Exception, match="esa run carbon"):
        tables.carbon_table(ctx, "carbon_value_country_year")
