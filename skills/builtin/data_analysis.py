"""data_analysis skill — 注入沙箱后执行"""
import json
import os
import sys
from pathlib import Path


def run(file_path: str, analysis_type: str = "summary", focus_columns: list = None) -> dict:
    try:
        import pandas as pd
    except ImportError:
        return {"error": "pandas 未安装，请 pip install pandas"}

    workdir = Path(os.environ.get("SANDBOX_WORKDIR", "."))
    fp = workdir / file_path
    if not fp.exists():
        return {"error": f"文件不存在: {file_path}，workdir={workdir}"}

    df = pd.read_csv(fp) if fp.suffix == ".csv" else pd.read_excel(fp)
    if focus_columns:
        df = df[[c for c in focus_columns if c in df.columns]]

    numeric = df.select_dtypes("number")
    result: dict = {"rows": len(df), "columns": list(df.columns), "type": analysis_type}

    if analysis_type in ("summary", "full"):
        result["summary"] = {
            col: {
                "mean": round(float(numeric[col].mean()), 2),
                "min": round(float(numeric[col].min()), 2),
                "max": round(float(numeric[col].max()), 2),
                "std": round(float(numeric[col].std()), 2),
            }
            for col in numeric.columns
        }

    if analysis_type in ("trend", "full") and len(df) >= 2:
        result["trends"] = {}
        for col in numeric.columns[:5]:
            vals = numeric[col].dropna().tolist()
            diff = vals[-1] - vals[0] if len(vals) >= 2 else 0
            result["trends"][col] = {
                "start": round(vals[0], 2) if vals else None,
                "end": round(vals[-1], 2) if vals else None,
                "change": round(diff, 2),
                "pct_change": round(diff / vals[0] * 100, 1) if vals and vals[0] != 0 else None,
            }

    # 生成 Markdown 报告
    lines = [f"# 数据分析报告\n\n文件: `{file_path}` | 行数: {len(df)} | 列数: {len(df.columns)}\n"]
    lines.append(f"\n## 字段\n{', '.join(df.columns)}\n")
    if "summary" in result:
        lines.append("\n## 基础统计\n")
        for col, s in result["summary"].items():
            lines.append(f"- **{col}**: 均值={s['mean']}, 最小={s['min']}, 最大={s['max']}, 标准差={s['std']}\n")
    if "trends" in result:
        lines.append("\n## 趋势\n")
        for col, t in result["trends"].items():
            pct = f"({t['pct_change']}%)" if t.get("pct_change") is not None else ""
            lines.append(f"- **{col}**: {t['start']} → {t['end']}，变化 {t['change']} {pct}\n")

    report_path = workdir / "report.md"
    report_path.write_text("".join(lines), encoding="utf-8")
    result["report_path"] = "report.md"
    return result


if __name__ == "__main__":
    args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(run(**args), ensure_ascii=False, indent=2))
