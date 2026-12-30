"""Read-only navigation within positively recognized army surfaces."""

from .errors import FlowError


def open_current_army(session, home, evidence: list):
    """Use the current client's observed army entrance without starting a match."""
    if home.scene != "village":
        raise FlowError("Army navigation requires a recognized village")
    if getattr(session, "client_version", None) != "19.32.21":
        raise FlowError("Army navigation requires a supported client version")
    session.click(home, "attack")
    menu = session.wait_for({"search"}, timeout_sec=30, label="army-menu")
    evidence.append(menu.screenshot_path)
    session.click(menu, "edit_army")
    return session.wait_for({"training"}, timeout_sec=30, label="inspect-army")
