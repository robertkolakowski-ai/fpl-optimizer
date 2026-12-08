"""Browser smoke test of the SPA against mock data (catches runtime JS errors
that `node --check` cannot see).

Runs when Playwright + a Chromium are available. CI sets E2E=1 (and installs
the browser), which turns "skip" into "fail" so regressions can't hide.
Locally: `pip install playwright && playwright install chromium`, or point
CHROMIUM_PATH at an existing Chromium binary.
"""
from __future__ import annotations

import os
import socket
import threading

import pytest

pw = pytest.importorskip("playwright.sync_api", reason="playwright not installed")

ROUTES = ["#/hjem", "#/plan", "#/kaptein", "#/liga", "#/spillere", "#/p/transfers-multigw",
          "#/p/transfers-chips", "#/innstillinger"]
IGNORED = ("fonts.googleapis", "fonts.gstatic", "resources.premierleague", "ERR_CONNECTION", "ERR_NAME_NOT_RESOLVED",
           "net::ERR", "Failed to load resource")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    from werkzeug.serving import make_server

    from fpl_optimizer.web import app

    app.config["TESTING"] = True
    port = _free_port()
    srv = make_server("127.0.0.1", port, app, threaded=True)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}/"
    srv.shutdown()


@pytest.fixture(scope="module")
def browser():
    required = os.environ.get("E2E") == "1"
    with pw.sync_playwright() as p:
        kw = {"headless": True, "args": ["--no-sandbox"]}
        if os.environ.get("CHROMIUM_PATH"):
            kw["executable_path"] = os.environ["CHROMIUM_PATH"]
        try:
            b = p.chromium.launch(**kw)
        except Exception as e:  # browser binary missing
            if required:
                raise
            pytest.skip(f"chromium not available: {e}")
        yield b
        b.close()


def _page(browser, errors, mobile=True):
    ctx = browser.new_context(viewport={"width": 390, "height": 844} if mobile else {"width": 1440, "height": 900},
                              service_workers="block")
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("console", lambda m: m.type == "error" and not any(i in m.text for i in IGNORED)
            and errors.append(f"console: {m.text}"))
    return page


def test_primary_routes_render_without_js_errors(server, browser):
    errors: list[str] = []
    page = _page(browser, errors)
    page.goto(server, wait_until="domcontentloaded")
    page.wait_for_timeout(1200)
    for r in ROUTES:
        page.evaluate(f"location.hash = '{r}'")
        page.wait_for_timeout(500)
        active = page.evaluate("document.querySelector('.nav-panel.active')?.id")
        assert active, f"no active panel for {r}"
    assert not errors, "\n".join(errors[:10])


def test_explore_sheet_is_accessible(server, browser):
    errors: list[str] = []
    page = _page(browser, errors)
    page.goto(server + "#/kaptein", wait_until="domcontentloaded")
    page.wait_for_timeout(800)
    assert page.evaluate("document.querySelector('.bottom-nav button.active')?.dataset.tab") == "captain"
    page.click("#bn-more-btn")
    assert page.get_attribute("#bn-more-btn", "aria-expanded") == "true"
    page.wait_for_timeout(150)
    assert page.evaluate("document.getElementById('more-menu').contains(document.activeElement)")
    page.keyboard.press("Escape")
    assert page.get_attribute("#bn-more-btn", "aria-expanded") == "false"
    assert page.evaluate("document.activeElement.id") == "bn-more-btn"
    assert not errors, "\n".join(errors[:10])


def test_optimizer_and_player_modal(server, browser):
    errors: list[str] = []
    page = _page(browser, errors, mobile=False)
    page.goto(server + "#/plan", wait_until="domcontentloaded")
    page.wait_for_timeout(800)
    page.evaluate("AppState.userId = 100001")
    page.evaluate("runOptimizer()")
    page.wait_for_function("!document.getElementById('loader').classList.contains('active')", timeout=90000)
    assert not page.inner_text("#error").strip(), page.inner_text("#error")
    assert "hidden" not in (page.get_attribute("#results", "class") or "")
    assert page.locator("#opt-user-plan-options .plan-option").count() >= 2
    assert page.locator("#opt-user-plan-options .plan-option.recommended").count() == 1
    # «Godta plan» on the recommended card → saved for next GW, then visible in Arkiv
    btn = page.locator(".plan-option.recommended .po-accept:visible").first
    if btn.count() == 0:  # desktop layout may show the plan in the hidden twin container
        btn = page.locator(".plan-option.recommended .po-accept").first
        btn.evaluate("b => b.click()")
    else:
        btn.click()
    page.wait_for_selector(".po-accept.accepted", state="attached", timeout=10000)
    page.evaluate("openPlayerModal(4)")
    page.wait_for_selector("#player-modal-content .xpts-why", timeout=15000)
    assert page.locator("#player-modal-content .xpts-why .xw-bar span").count() >= 3
    assert not errors, "\n".join(errors[:10])


def test_captain_league_eo_and_player_link(server, browser):
    """Returning user with a mini-league: EO table renders; .plink opens the modal by keyboard."""
    errors: list[str] = []
    page = _page(browser, errors)
    page.add_init_script("localStorage.setItem('fpl_user_id','100001');localStorage.setItem('fpl_liga_active','9001');"
                         "localStorage.setItem('fpl_tour_seen','1')")
    page.goto(server + "#/kaptein", wait_until="domcontentloaded")
    page.wait_for_selector("#captain-eo .eo-table", timeout=30000)
    assert page.locator("#captain-eo tbody tr").count() >= 3
    page.locator("#captain-eo .plink").first.focus()
    page.keyboard.press("Enter")
    page.wait_for_selector("#player-modal-content .xpts-why", timeout=15000)
    assert not errors, "\n".join(errors[:10])


def test_home_live_gameweek_mode(server, browser, monkeypatch):
    """During a live GW Hjem shows the live card: projected score + live mini-league table."""
    from fpl_optimizer import mock_fpl, web

    monkeypatch.setenv("FPL_MOCK_LIVE", "1")
    mock_fpl._world.cache_clear()
    web._cache.clear()
    try:
        errors: list[str] = []
        page = _page(browser, errors)
        page.add_init_script("localStorage.setItem('fpl_user_id','100001');localStorage.setItem('fpl_liga_active','9001');"
                             "localStorage.setItem('fpl_tour_seen','1')")
        page.goto(server + "#/hjem", wait_until="domcontentloaded")
        page.wait_for_selector("#home-live:not([hidden]) .hl-big", timeout=30000)
        assert page.locator("#home-live .hl-league tbody tr").count() >= 3
        assert int(page.locator("#home-live .hl-big").inner_text()) > 0
        assert not errors, "\n".join(errors[:10])
    finally:
        mock_fpl._world.cache_clear()
        web._cache.clear()


def test_arkiv_honesty_and_plan_history(server, browser):
    """Arkiv renders the honesty section (backtests even with an empty log) and the accept-plan history."""
    errors: list[str] = []
    page = _page(browser, errors)
    page.add_init_script("localStorage.setItem('fpl_user_id','100001');localStorage.setItem('fpl_tour_seen','1')")
    page.goto(server + "#/arkiv", wait_until="domcontentloaded")
    page.wait_for_selector("#honesty .hon-bt", state="attached", timeout=30000)
    page.wait_for_selector("#plan-history h3", state="attached", timeout=30000)
    assert page.locator("#honesty .hon-bt tbody tr").count() >= 2
    assert not errors, "\n".join(errors[:10])
