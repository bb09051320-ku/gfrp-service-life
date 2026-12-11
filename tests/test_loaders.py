"""Upload detection: a raw force export must never crash the table loader."""
from gfrp import loaders


class Up:
    def __init__(self, name, text):
        self.name, self._b = name, text.encode("utf-8-sig")
        self.size = len(self._b)

    def getvalue(self):
        return self._b


RAW = ("Point ID,Time,Force,Calculated velocity,Calculated displacement,Calculated energy\n"
       "Rows,ms,N,m/s,mm,J\n"
       + "".join(f"{i},{-1 + i * 0.001:.3f},1.0,,,,\n" for i in range(5))
       + "".join(f"{i + 5},{i * 0.01:.3f},{f},3.0,{i * 0.1:.2f},{e},\n"
                 for i, (f, e) in enumerate([(50, 0), (900, 1), (2000, 3), (1200, 4),
                                             (300, 3.5), (5, 3.4)])))


def test_raw_force_csv_detected_and_parsed():
    df, traces, msgs = loaders.load_impact_uploads([Up("3000 hr C-75%.csv", RAW)])
    assert len(traces) == 1 and df.loc[0, "peak_force_N"] == 2000
    assert df.loc[0, "coating"] == "C" and df.loc[0, "ageing_h"] == 3000
    assert df.loc[0, "energy_pct"] == 75 and not msgs


def test_semicolon_table_with_aliases():
    txt = "Specimen;Coating;Ageing (h);Energy (%);Peak force (N)\nA;Uncoated;0;75;7600\n"
    df, _, msgs = loaders.load_impact_uploads([Up("t.csv", txt)])
    assert not msgs and df.loc[0, "coating"] == "UC" and df.loc[0, "peak_force_N"] == 7600


def test_bad_table_gives_message_not_exception():
    df, _, msgs = loaders.load_impact_uploads([Up("t.csv", "a,b\n1,2\n")])
    assert df is None and "missing column" in msgs[0]
