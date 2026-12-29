"""Đóng gói web demo Siêu thị Việt thành 1 file HTML duy nhất (mở trực tiếp, không cần CMD)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build() -> Path:
    html = (ROOT / "web_vn" / "index.html").read_text(encoding="utf-8")
    data = json.loads((ROOT / "outputs" / "groceries_vn" / "groceries_vn_data.json").read_text(encoding="utf-8"))
    data_json = json.dumps(data, ensure_ascii=False).replace("</script>", r"<\/script>")

    inject = f"window.__EMBEDDED_DATA__ = {data_json};\n    const state = {{"
    assert "const state = {" in html, "state block not found"
    html = html.replace("const state = {", inject, 1)

    old_rec = '''    async function fetchRecommendations() {
      const box = document.getElementById("recList");
      if (!state.cart.length) {
        box.innerHTML = `<div class="empty">Hãy thêm sản phẩm vào giỏ hàng để xem gợi ý mua kèm tự động!</div>`;
        return;
      }
      const minLift = document.getElementById("liftSlider").value;
      const minConf = document.getElementById("confSlider").value;
      const qs = new URLSearchParams({ items: state.cart.join("|"), min_lift: minLift, min_conf: minConf });
      const res = await fetch("/api/recommend?" + qs.toString());
      const json = await res.json();'''

    new_rec = '''    function computeRecommendations(cartRaw, minLift, minConf, topK = 12) {
      const cartSet = new Set(cartRaw.map((x) => x.trim().toLowerCase()).filter(Boolean));
      if (!cartSet.size) return [];
      const prodMap = new Map(state.data.products.map((p) => [p.raw.toLowerCase(), p]));
      const candidates = new Map();
      for (const rule of state.data.rules) {
        if (rule.lift < minLift || rule.confidence < minConf) continue;
        const antMatch = rule.ant_raw.every((x) => cartSet.has(x.toLowerCase()));
        if (!antMatch) continue;
        rule.con_raw.forEach((targetRaw, i) => {
          const key = targetRaw.toLowerCase();
          if (cartSet.has(key)) return;
          const pinfo = prodMap.get(key) || {};
          const prev = candidates.get(key);
          const better = !prev || rule.lift > prev.lift || (rule.lift === prev.lift && rule.confidence > prev.confidence);
          if (better) {
            candidates.set(key, {
              raw: targetRaw,
              name: rule.con_vn[i],
              icon: pinfo.icon || "🛒",
              category: pinfo.category || "Khác",
              triggered_by: rule.ant_vn,
              support: rule.support,
              confidence: rule.confidence,
              lift: rule.lift,
              conviction: rule.conviction,
              test_lift: rule.test_lift,
              generalized: rule.generalized,
              matched_rules: prev ? prev.matched_rules + 1 : 1,
            });
          } else {
            prev.matched_rules += 1;
          }
        });
      }
      return Array.from(candidates.values())
        .sort((a, b) => (b.lift - a.lift) || (b.confidence - a.confidence) || (b.support - a.support))
        .slice(0, topK);
    }

    async function fetchRecommendations() {
      const box = document.getElementById("recList");
      if (!state.cart.length) {
        box.innerHTML = `<div class="empty">Hãy thêm sản phẩm vào giỏ hàng để xem gợi ý mua kèm tự động!</div>`;
        return;
      }
      const minLift = Number(document.getElementById("liftSlider").value);
      const minConf = Number(document.getElementById("confSlider").value);
      const json = { recommendations: computeRecommendations(state.cart, minLift, minConf) };'''

    assert old_rec in html, "old_rec block not found"
    html = html.replace(old_rec, new_rec, 1)

    old_init = '''      const res = await fetch("/api/data");
      state.data = await res.json();'''
    assert old_init in html, "old_init block not found"
    html = html.replace(old_init, "      state.data = window.__EMBEDDED_DATA__;", 1)

    out = ROOT / "demo_sieu_thi_viet.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    out_path = build()
    content = out_path.read_text(encoding="utf-8")
    print(
        f"Created: {out_path} | Size: {out_path.stat().st_size / 1024:.1f} KB "
        f"| Any /api/ left?: {'/api/' in content} | Any fetch( left?: {'fetch(' in content}"
    )
