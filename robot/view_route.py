"""Exp429. Request a guarded search, then an offset relative to the goal estimated on that walk."""
from robot import rank_routes, search_menu

ROUTES = ("gain", *rank_routes.MENU[1:])


class Scan(search_menu.Scan):
    def __init__(self, speeds, schedule, route, predict=None, *, constant=False):
        if route not in (*ROUTES, "spinhold") or (constant or route == "gain") and predict is None:
            raise ValueError("missing route or Gain predictor")
        super().__init__(speeds, schedule, predict)
        self.route, self.constant = route, constant

    def select(self, scores):
        if self.route == "gain" or self.constant and not self.checks:
            return super().select(scores)
        return self.route


def schedules(offers):
    from robot import search_menu_fixed

    actions = search_menu.available(offers)
    hold = search_menu_fixed.controls(offers)["hold"]
    return {a: t for a, t in actions.items() if a in search_menu.FIXED or a == hold}


def execution(menus, blank, schedule, route):
    if not blank:
        schedule, route = "turn", "gain"
    elif schedule not in menus:
        schedule = "turn"
    menu = menus[schedule]
    if route == "gain" or not menu["spinhold"]["bend"]:
        route = menu["spinhold"]["gain"] or "spinhold"
    return menu[route]
