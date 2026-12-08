"""Every tunable number and vocabulary of the generator, with its reason.

``data/DATA_CARD.md`` documents these; nothing else in the package contains a
distribution parameter.
"""

from __future__ import annotations

GENERATOR_VERSION = "2.2"

#: Dataset splits: same code, different seed. ``dev`` is for prompt iteration,
#: ``heldout`` is scored once at the end.
SPLIT_SEEDS: dict[str, int] = {"dev": 42, "heldout": 2026}
#: Notice wording family of each split. Every family shares a core of sentence
#: patterns and layouts and adds its own; ``heldout`` wording never appears in
#: ``dev`` notices and vice versa. Other seeds use ``DEFAULT_NOTICE_FAMILY``.
NOTICE_FAMILIES: tuple[str, ...] = ("dev", "heldout")
DEFAULT_NOTICE_FAMILY = "dev"

# --------------------------------------------------------------------------
# Sizes
# --------------------------------------------------------------------------

N_SKUS = 160
N_HISTORICAL_POS = 400
HISTORY_WINDOW_DAYS = 540

#: Scenario mix (40 events). Mitigate and monitor are balanced within every
#: scope type so that neither scope nor order count predicts the outcome.
N_SINGLE_SUPPLIER = {"mitigate": 9, "monitor": 9}
N_PORT_EVENTS = {"mitigate": 3, "monitor": 3}
N_REGION_EVENTS = {"mitigate": 2, "monitor": 2}
SUPPLIERS_PER_GROUP = (2, 3)        # suppliers at a struck port / in a struck region
ORDERS_PER_SINGLE = (1, 3)          # open orders of a single-supplier scenario
ORDERS_PER_GROUP_SUPPLIER = (1, 2)  # open orders per supplier in a port / region event
REAL_ENTITY_FAULTS = ("missing_delay", "missing_delay",
                      "contradictory_delay", "contradictory_delay")
N_BYSTANDER_SUPPLIERS = 8           # suppliers with open orders that no event touches
ORDERS_PER_BYSTANDER = (1, 3)
N_IDLE_SUPPLIERS = 2                # supplier-scoped no-exposure scenarios
N_IDLE_PORTS = 2                    # port-scoped no-exposure scenarios
P_PSEUDO_RISK = 0.4                 # share of non-assessed orders planned like at-risk ones

# --------------------------------------------------------------------------
# Geography
# --------------------------------------------------------------------------

#: Ports that host supplier- and port-scoped events (region, country, port).
GENERAL_PORTS: list[tuple[str, str, str]] = [
    ("East Asia", "China", "Shanghai"),
    ("East Asia", "China", "Ningbo"),
    ("East Asia", "China", "Shenzhen"),
    ("East Asia", "Taiwan", "Kaohsiung"),
    ("East Asia", "Japan", "Yokohama"),
    ("East Asia", "South Korea", "Busan"),
    ("Southeast Asia", "Vietnam", "Hai Phong"),
    ("Southeast Asia", "Vietnam", "Ho Chi Minh City"),
    ("Southeast Asia", "Malaysia", "Port Klang"),
    ("Southeast Asia", "Thailand", "Laem Chabang"),
    ("Southeast Asia", "Philippines", "Manila"),
    ("Southeast Asia", "Indonesia", "Tanjung Priok"),
    ("Western Europe", "Netherlands", "Rotterdam"),
    ("Western Europe", "Germany", "Hamburg"),
    ("Western Europe", "Belgium", "Antwerp"),
    ("Western Europe", "Italy", "Genoa"),
    ("Western Europe", "Spain", "Valencia"),
    ("North America", "United States", "Houston"),
    ("North America", "United States", "Savannah"),
    ("North America", "Canada", "Vancouver"),
    ("North America", "Mexico", "Veracruz"),
]
#: Regions used whole: four are struck by region events, one hosts only
#: suppliers without open orders, one hosts only bystanders (chosen per seed).
SPECIAL_REGIONS: dict[str, list[tuple[str, str]]] = {
    "South Asia": [("India", "Nhava Sheva"), ("India", "Chennai"),
                   ("Bangladesh", "Chittagong"), ("Sri Lanka", "Colombo")],
    "Latin America": [("Brazil", "Santos"), ("Colombia", "Cartagena"), ("Peru", "Callao")],
    "Eastern Europe": [("Poland", "Gdansk"), ("Romania", "Constanta"), ("Slovenia", "Koper")],
    "Middle East": [("United Arab Emirates", "Jebel Ali"), ("Saudi Arabia", "Dammam"),
                    ("Oman", "Sohar")],
    "Africa": [("South Africa", "Durban"), ("Kenya", "Mombasa"), ("Ghana", "Tema")],
    "Oceania": [("Australia", "Melbourne"), ("New Zealand", "Tauranga"),
                ("Australia", "Brisbane")],
}
#: Median supplier lead time in days by region (buyer is in the US Midwest).
LEAD_MEDIAN_DAYS = {
    "North America": 6, "Latin America": 14, "Western Europe": 22, "Eastern Europe": 24,
    "Middle East": 30, "Oceania": 32, "East Asia": 34, "Southeast Asia": 36, "Africa": 38,
    "South Asia": 40,
}
LEAD_SIGMA = 0.25                   # supplier-level spread around the regional median
LINK_LEAD_SIGMA = 0.15              # part-level spread around the supplier's mean
MIN_LINK_LEAD_DAYS = 3
RELIABILITY_BETA = (8.0, 2.0)

COMPANY_SUFFIX = {
    "China": "Co., Ltd.", "Taiwan": "Co., Ltd.", "Japan": "K.K.", "South Korea": "Co., Ltd.",
    "Vietnam": "JSC", "Malaysia": "Sdn. Bhd.", "Thailand": "Co., Ltd.", "Philippines": "Inc.",
    "Indonesia": "PT", "Netherlands": "B.V.", "Germany": "GmbH", "Belgium": "N.V.",
    "Italy": "S.p.A.", "Spain": "S.L.", "United States": "Inc.", "Canada": "Ltd.",
    "Mexico": "S.A. de C.V.", "India": "Pvt. Ltd.", "Bangladesh": "Ltd.", "Sri Lanka": "Ltd.",
    "Brazil": "Ltda.", "Colombia": "S.A.S.", "Peru": "S.A.C.", "Poland": "Sp. z o.o.",
    "Romania": "S.A.", "Slovenia": "Ltd.", "United Arab Emirates": "FZE",
    "Saudi Arabia": "Co., Ltd.", "Oman": "LLC", "South Africa": "(Pty) Ltd.", "Kenya": "Ltd.",
    "Ghana": "Ltd.", "Australia": "Pty Ltd.", "New Zealand": "Ltd.",
}
NAME_ROOTS = [
    "Halvorsen", "Kestrel", "Brightwater", "Tavistock", "Orlanda", "Quillon", "Veridian",
    "Marlowe", "Senkai", "Dunmore", "Calloway", "Zentaro", "Ostrava", "Lindqvist", "Pemberton",
    "Aravali", "Hokuto", "Castellan", "Ridgemont", "Yunhai", "Fairholme", "Tessaly", "Norvik",
    "Baixian", "Graywood", "Solvane", "Kandara", "Wexford", "Minato", "Delacroix", "Stanhope",
    "Jintao", "Averill", "Corvane", "Thandeka", "Lorimer", "Maruzen", "Petrova", "Ellsworth",
    "Xinglong", "Rosendahl", "Garrick", "Samudra", "Iverness", "Belmonte", "Kowalik", "Ashgrove",
    "Tambora", "Vossler", "Harcastle", "Meridale", "Okonjo", "Strathmore", "Liangshan",
    "Fenwick", "Calderon", "Nakamura", "Brennick", "Sorrento", "Valdane", "Hartwell", "Qingyuan",
    "Drummond", "Esperanza", "Wolcott", "Tirupati", "Ansbach", "Montclair", "Bergstrom",
    "Kilbride", "Zhaoyang", "Ravenhall", "Pradesh", "Lucerna", "Whitlock", "Ferrand", "Osgood",
    "Tanaka", "Hollis", "Mirabel", "Cranleigh", "Sundaram", "Ulverton", "Eastlake",
]
NAME_DESCRIPTORS = [
    "Precision Components", "Fasteners", "Polymers", "Electronics", "Castings", "Hydraulics",
    "Bearings", "Wire & Cable", "Industrial Supply", "Metalworks", "Plastics", "Controls",
    "Machining", "Tooling", "Sealing Systems", "Motion Systems",
]
SKU_PARTS = {
    "Fasteners": ["Hex Bolt", "Lock Nut", "Flange Screw", "Rivet", "Washer"],
    "Bearings": ["Ball Bearing", "Roller Bearing", "Bushing", "Thrust Bearing"],
    "Electronics": ["Control Board", "Sensor Module", "Relay", "Connector"],
    "Hydraulics": ["Hydraulic Valve", "Pump Housing", "Cylinder Rod", "Hose Fitting"],
    "Castings": ["Gear Housing", "Mounting Bracket", "Manifold Casting"],
    "Polymers": ["Gasket", "O-Ring", "Cable Gland", "Protective Cap"],
    "Electrical": ["Wire Harness", "Motor Winding", "Terminal Block", "Fuse Holder"],
}

# --------------------------------------------------------------------------
# SKU and commercial-term distributions
# --------------------------------------------------------------------------

DEMAND_LOG_MEDIAN, DEMAND_SIGMA, DEMAND_CLIP = 40.0, 0.9, (2.0, 2000.0)
UNIT_COST_LOG_MEDIAN, UNIT_COST_SIGMA, UNIT_COST_CLIP = 25.0, 1.0, (0.5, 2000.0)
DEMAND_CV_RANGE = (0.15, 0.5)
CRITICALITY_P = {"low": 0.3, "medium": 0.4, "high": 0.3}
#: Stock-out penalty per unit per day short, as a multiple of unit cost. A
#: missing component idles output worth a multiple of the part's own cost, and
#: more so the more critical the part. The ranges overlap on purpose:
#: criticality is a coarse class, the cost of a line-down day varies inside it.
#: The floor is one unit cost per day: a line that waits for a part loses at
#: least the part's own value in output for every unit it cannot build, so a
#: long stock-out is never cheap just because the part is cheap.
PENALTY_MULT = {"low": (1.0, 3.0), "medium": (2.0, 6.0), "high": (4.0, 12.0)}
ALTERNATE_COUNT_P = [0.15, 0.40, 0.30, 0.15]   # P(0, 1, 2, 3 alternates)
PRIMARY_PRICE_SIGMA = 0.05          # primary price = unit cost x lognormal(0, sigma)
#: An alternate is never cheaper than the incumbent (it would be the primary):
#: price = primary price x (1 + U(base) + NEARSHORE x share of lead time saved).
ALTERNATE_BASE_PREMIUM = (0.02, 0.12)
NEARSHORE_PREMIUM = 0.30
#: Premium freight / overtime wins back this share of the lane's lead time.
EXPEDITE_SAVED_SHARE = (0.15, 0.35)
#: Premium freight surcharge as % of order value.
EXPEDITE_PREMIUM_PCT = (8.0, 30.0)
ORDER_COVER_DAYS = (14, 45)         # order quantity in days of mean demand
NATURAL_COVER_MEDIAN, NATURAL_COVER_SIGMA = 35.0, 0.5
SAFETY_STOCK_Z = 1.65               # 95 % cycle service level
MAX_ETA_OFFSET_DAYS = 45
#: Share of open shipments whose carrier ETA already slipped past the
#: original ETA before any notice, and by how many days.
P_PRIOR_SLIP, PRIOR_SLIP_DAYS = 0.3, (1, 5)

P_HISTORY_ALTERNATE = 0.2
EARLY_SLIPS = [-2, -1, 0, 0, 0]
LATE_SLIP_MEDIAN, LATE_SLIP_SIGMA, LATE_SLIP_CAP = 4.0, 0.8, 45

# --------------------------------------------------------------------------
# Events and margins
# --------------------------------------------------------------------------

EVENT_TYPES_BY_SCOPE = {
    "supplier": ["strike", "quality_hold", "customs", "factory_fire"],
    "port": ["port_congestion", "strike", "weather", "customs"],
    "region": ["strike", "weather"],
}
#: Delay in days, uniform per type. The ranges are wide and overlapping on
#: purpose: a narrow pooled delay distribution would let one constant stand in
#: for the delay stated in the notice.
DELAY_RANGE = {
    "port_congestion": (3, 21), "strike": (3, 30), "quality_hold": (3, 25),
    "weather": (2, 14), "customs": (2, 20), "factory_fire": (10, 30),
}
#: Each monitor scenario is matched to one mitigate scenario (any scope, its
#: own independently drawn event type) and takes that scenario's delay plus a
#: shift drawn uniformly from this symmetric range, clipped to its own type's
#: range. Delay length then says nothing about the outcome, and neither does
#: "the longer of two similar notices".
TWIN_DELAY_SHIFT = (-3, 3)
#: One mitigate event per dataset has a delay of at most this many days: a
#: brief disruption that still hurts a part which was due within days. It is
#: the only setting in which the 3-day expedite minimum can decide an answer
#: without "wait" being the answer to a long shortage.
BRIEF_MITIGATE_MAX_DELAY = 3
#: Share of assessed SKUs placed within NEAR_DAYS days of the at-risk
#: boundary (at risk by 1-2 days, or safe with 0-1 spare days). Applied as a
#: quota to the at-risk and to the safe SKUs separately.
NEAR_BOUNDARY_SHARE = 0.5
NEAR_DAYS = 2
#: The other SKUs get a margin up to this share of the event's delay, so
#: margins are comparable in size to the delays without being giveaways.
FAR_MARGIN_SHARE = 0.6
#: In a mitigate scenario every affected SKU is at risk with this probability;
#: otherwise the number at risk is uniform on 1..n.
P_ALL_AT_RISK = 0.4
#: Outside the engineered exact ties the best option of an at-risk SKU must
#: beat the runner-up by at least this much money AND this share of the
#: runner-up's total, so that no answer hinges on rounding.
MIN_BEST_GAP_ABS = 5.0
MIN_BEST_GAP_SHARE = 0.05
#: "Wait" is only aimed at when the SKU is short by at most this many days.
#: For a longer shortage it stays the answer only when neither expediting nor
#: any eligible alternate is cheaper at every order placement tried.
WAIT_TARGET_MAX_DAYS_SHORT = 3
#: Engineered cases may nudge a SKU's mean demand by up to this many units
#: and its stock-out penalty by up to this relative amount.
MAX_DEMAND_NUDGE_TENTHS = 5
MAX_PENALTY_NUDGE = 0.03
#: Link draws tried per ineligible supplier when engineering a blocked alternate.
BLOCKED_LINK_DRAWS = 3
#: A helper alternate added so that "alternate" can win must have a lead-time
#: mean of at least this share of the primary's (no magic nearshore source).
HELPER_ALTERNATE_MIN_LEAD_RATIO = 0.5

SOURCES = {
    "port_congestion": ["port_authority_bulletin", "logistics_provider_alert"],
    "strike": ["news_wire", "logistics_provider_alert"],
    "quality_hold": ["supplier_email", "quality_portal"],
    "weather": ["news_wire", "logistics_provider_alert"],
    "customs": ["customs_broker_notice", "logistics_provider_alert"],
    "factory_fire": ["news_wire", "supplier_email"],
}
FALLBACK_SOURCE = "logistics_provider_alert"
EMAIL_SOURCES = frozenset({"supplier_email", "customs_broker_notice",
                           "logistics_provider_alert"})
MAX_EVENT_AGE_DAYS = 3

# --------------------------------------------------------------------------
# Notice difficulty mix (quotas, not independent draws, so every seed has them)
# --------------------------------------------------------------------------

PLAIN_NOTICE_SHARE = 0.4
#: Every notation is a shared capability: both splits draw from the same
#: mix, so a tool or prompt for hours, sums or ISO dates can be developed on
#: dev. (Up to version 2.1 hours, sums and ISO dates existed only in heldout
#: wording, which made the tools built for them a held-out leak.) "hours"
#: falls back to digits above ``notices.MAX_DAYS_IN_HOURS`` days.
PLAIN_DELAY_FORMATS = {"digits": 0.4, "words": 0.3, "hours": 0.3}
HARD_DELAY_FORMATS = {"date_shift": 0.25, "corrected": 0.2, "weeks": 0.2, "sum": 0.15,
                      "words": 0.1, "digits": 0.1}
P_HARD_LONG_FORM = 0.75
P_HARD_UNAFFECTED = 0.6
P_LONG_DURATION_DISTRACTOR = 0.5
VARIED_NAME_SHARE = 0.35
#: Share of a split's notices written entirely in that split's own wording
#: (incident, affected-orders and impact sentences, and the long-form layout).
FAMILY_ONLY_SHARE = 0.5
#: Usable notices per scope type that identify the entity only by a reference
#: that has to be looked up in the tables (see notices.REFERENCE_MENTION).
N_INDIRECT_REFERENCES = {"supplier": 4, "port": 2}

# --------------------------------------------------------------------------
# Validation floors and ceilings (see validate.py; measured values are printed)
# --------------------------------------------------------------------------

MIN_BYSTANDER_ORDERS = 10
MIN_NEAR_SHARE = 0.3                # of at-risk and of safe SKUs, each
MIN_OPTION_WINS = 4                 # at-risk SKUs won by each option
MIN_AT_RISK_WITHOUT_ALTERNATE = 1
REQUIRED_RULE_TAGS = (
    "arrival_on_stockout_date", "exact_stock_division", "cost_tie_break",
    "tie_break_earliest_arrival", "tie_break_lowest_supplier_id",
    "alternate_hit_by_event", "alternate_on_hold", "expedite_min_days_clamp",
)
#: Shortcut ceilings, as accuracy above the majority-class baseline. Measured
#: over seeds 1-40 (in-sample, i.e. tuned on the answers): notice-free edge
#: median 0.11, max 0.22; constant-delay edge median 0.11, max 0.22;
#: criticality edge median 0.05, max 0.26; twin rules 0.29-0.68 around 0.50.
#: The ceilings sit at the top of those ranges, so a change that regresses
#: towards an exploitable design fails generation.
MAX_NOTICE_FREE_EDGE = 0.20
MAX_CONSTANT_DELAY_EDGE = 0.20
MAX_CRITICALITY_OPTION_EDGE = 0.25
MAX_OUTCOME_NO_ARITHMETIC_EDGE = 0.0   # on scenarios that need arithmetic
MAX_TWIN_RULE_EDGE = 0.20              # "longer delay of a group / pair -> mitigate"
MIN_FLIP_SHARE = {1: 0.15, 2: 0.30, 3: 0.35}   # labels flipped by a +/-k day error
#: The template parser fitted on the dev split's notices (shortcuts.py) reads
#: entity and delay of this share of notices. Measured over seeds 1-40: 34-40
#: of 40 (median 37) in fresh worlds written in dev wording; 13-21 of 40
#: (median 18) in worlds written in heldout wording. The floor guards the
#: baseline against becoming a strawman, the ceilings guard the heldout
#: wording against drifting back towards dev's.
MIN_DEV_PARSER_SHARE_SAME_FAMILY = 0.8
MAX_DEV_PARSER_SHARE_HELDOUT = 0.6
MAX_DEV_PARSER_SHARE_OTHER_FAMILY = 0.25   # on the notices in heldout-only wording
MIN_PLAIN_NOTICES = 10
MIN_NOTICE_FEATURES = {"long_form": 8, "unaffected_entity": 5, "date_shift": 3,
                       "corrected_figure": 3, "name_variant": 4, "distractor_duration": 3,
                       # shared notations: each must occur in every split
                       "weeks": 1, "hours": 1, "sum_of_parts": 1, "iso_dates": 1}
MIN_WINNING_ALTERNATE_LEAD_RATIO = 0.5   # median alt lead / primary lead among winners
