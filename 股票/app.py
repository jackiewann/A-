import json
import os
import sys
import sqlite3
from datetime import datetime

import akshare as ak
from flask import Flask, jsonify, render_template, request
from openai import OpenAI

# PyInstaller 打包后模板路径适配
if getattr(sys, "frozen", False):
    _tpl = os.path.join(sys._MEIPASS, "templates")
    app = Flask(__name__, template_folder=_tpl)
else:
    app = Flask(__name__)

# ---------- DeepSeek AI 配置 ----------
DEEPSEEK_KEY = os.environ.get("DEEPSEEK_API_KEY", "") or "sk-e8bcda49958c417b89941a24a1e0f48c"
AI_CLIENT = OpenAI(api_key=DEEPSEEK_KEY, base_url="https://api.deepseek.com") if DEEPSEEK_KEY else None

# ---------- 数据库（exe 同级目录） ----------
if getattr(sys, "frozen", False):
    DB = os.path.join(os.path.dirname(sys.executable), "stock_data.db")
else:
    DB = "stock_data.db"


def init_db():
    with sqlite3.connect(DB) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS query_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stock_code TEXT NOT NULL,
                stock_name TEXT,
                query_time TEXT NOT NULL,
                news_data TEXT,
                overall_sentiment TEXT
            )"""
        )


init_db()

# ---------- 关键词分析（AI 失败时的兜底方案） ----------
POSITIVE_WORDS = [
    "利好", "增长", "大增", "盈利", "扭亏", "突破", "上涨", "涨停",
    "中标", "签约", "订单", "合作", "战略", "投资", "扩产", "增持",
    "回购", "分红", "高送转", "业绩预增", "超预期", "创新高",
    "获批", "注册", "上市", "量产", "突破性", "领先", "龙头",
    "营收增长", "净利润增长", "毛利率提升", "合同", "中标",
    "战略合作", "设立", "定增", "股权激励", "研发成功",
]

NEGATIVE_WORDS = [
    "利空", "下降", "下滑", "大跌", "亏损", "减持", "处罚", "诉讼",
    "调查", "警示", "退市", "风险", "冻结", "质押", "违约", "暴雷",
    "停产", "限产", "解禁", "业绩预降", "不及预期", "跌停",
    "终止", "取消", "暂停", "警示函", "监管", "立案", "投诉",
    "造假", "财务造假", "信披违规", "内幕交易", "操纵市场",
    "商誉减值", "计提", "债务违约", "破产", "重组失败",
    "净利润下滑", "营收下滑", "毛利率下降", "高管减持",
]


def fallback_analyze(news_list):
    """关键词兜底分析"""
    for n in news_list:
        text = n["title"] + n.get("content", "")
        pos = sum(1 for w in POSITIVE_WORDS if w in text)
        neg = sum(1 for w in NEGATIVE_WORDS if w in text)
        if pos > neg:
            n["sentiment"] = "利好"
            n["reason"] = f"匹配到{pos}个正面关键词"
        elif neg > pos:
            n["sentiment"] = "利空"
            n["reason"] = f"匹配到{neg}个负面关键词"
        else:
            n["sentiment"] = "中性"
            n["reason"] = "未匹配到明显信号词"

    pos_count = sum(1 for n in news_list if n["sentiment"] == "利好")
    neg_count = sum(1 for n in news_list if n["sentiment"] == "利空")
    neutral_count = sum(1 for n in news_list if n["sentiment"] == "中性")
    total = len(news_list)

    return {
        "trend": "偏利好" if pos_count >= neg_count else "偏利空" if neg_count > pos_count else "中性偏震荡",
        "summary": f"共{total}条新闻，利好{pos_count}条、利空{neg_count}条、中性{neutral_count}条（关键词匹配，仅供参考）。",
        "advice": "此为关键词匹配结果，建议使用 AI 分析获得更准确的判断。",
        "stats": {"利好": pos_count, "利空": neg_count, "中性": neutral_count, "合计": total},
    }, news_list


# ---------- AI 分析 ----------
def ai_analyze(news_list, stock_name, stock_code):
    """使用 DeepSeek AI 分析新闻"""
    if not AI_CLIENT:
        return fallback_analyze(news_list)

    # 构建新闻文本
    news_text = ""
    for i, n in enumerate(news_list):
        body = n.get("content", "")[:300]
        news_text += f"\n[{i+1}] 标题：{n['title']}\n   内容：{body}\n   时间：{n.get('time','')} | 来源：{n.get('source','')}\n"

    prompt = f"""你是一位资深A股分析师。请分析以下关于"{stock_name}"（{stock_code}）的最新新闻，判断每条新闻对股价的影响。

{news_text}

请严格按以下JSON格式返回，不要输出任何其他内容：
```json
{{
  "news": [
    {{"id": 1, "sentiment": "利好", "reason": "一句话理由"}},
    {{"id": 2, "sentiment": "利好", "reason": "一句话理由"}},
    ...
  ],
  "overall": {{
    "trend": "偏利好",
    "summary": "2-3句话总结整体消息面和可能影响",
    "advice": "基于消息面给出操作参考建议（50字以内）"
  }}
}}
```

要求：
- sentiment 只能是"利好"、"利空"、"中性"之一
- trend 从"明显利好"、"偏利好"、"中性偏震荡"、"偏利空"、"明显利空"中选择
- reason 要简洁，点出影响股价的核心逻辑（如：业绩超预期、大额减持、政策利好等）
- summary 要综合所有新闻，给出整体判断和可能的影响
- advice 要具体可操作，说明需要关注什么信号
- 只输出JSON，不要输出分析过程"""

    try:
        resp = AI_CLIENT.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一位专业的A股分析师，擅长从新闻中提取影响股价的关键信息。你只输出JSON格式结果，不输出任何其他内容。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=2048,
            timeout=45,
        )

        result_text = resp.choices[0].message.content.strip()
        if result_text.startswith("```"):
            result_text = result_text.split("```json")[-1].split("```")[0].strip()
            if not result_text:
                result_text = resp.choices[0].message.content.strip().split("```")[1].split("```")[0].strip()

        ai_result = json.loads(result_text)

        # 映射回新闻列表
        ai_news_map = {}
        for item in ai_result.get("news", []):
            idx = item.get("id", -1) - 1
            if 0 <= idx < len(news_list):
                ai_news_map[idx] = item

        for i, n in enumerate(news_list):
            if i in ai_news_map:
                n["sentiment"] = ai_news_map[i].get("sentiment", "中性")
                n["reason"] = ai_news_map[i].get("reason", "")
            else:
                n["sentiment"] = "中性"
                n["reason"] = ""

        # 统计
        pos_count = sum(1 for n in news_list if n["sentiment"] == "利好")
        neg_count = sum(1 for n in news_list if n["sentiment"] == "利空")
        neutral_count = sum(1 for n in news_list if n["sentiment"] == "中性")
        total = len(news_list)

        overall = {
            "trend": ai_result["overall"].get("trend", "中性偏震荡"),
            "summary": ai_result["overall"].get("summary", ""),
            "advice": ai_result["overall"].get("advice", ""),
            "stats": {"利好": pos_count, "利空": neg_count, "中性": neutral_count, "合计": total},
        }

        return overall, news_list

    except Exception as e:
        print(f"[AI分析失败，使用关键词兜底] {e}")
        return fallback_analyze(news_list)


# ---------- 路由 ----------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/query", methods=["POST"])
def query_stock():
    code = request.json.get("code", "").strip()
    if not code:
        return jsonify({"error": "请输入股票代码"}), 400

    if code.isdigit() and len(code) < 6:
        code = code.zfill(6)

    try:
        # 1. 获取新闻
        news_df = ak.stock_news_em(symbol=code)
        if news_df is None or news_df.empty:
            return jsonify({"error": f"未找到股票 {code} 的相关新闻，请检查代码是否正确"}), 404

        # 2. 获取股票名称
        stock_name = code
        try:
            info_df = ak.stock_individual_info_em(symbol=code)
            if info_df is not None and not info_df.empty:
                name_row = info_df[info_df["item"] == "股票简称"]
                if not name_row.empty:
                    stock_name = name_row["value"].values[0]
        except Exception:
            pass

        # 3. 整理新闻数据
        news_list = []
        for _, row in news_df.head(20).iterrows():
            title = str(row.get("新闻标题", "") or row.get("title", ""))
            content = str(row.get("新闻内容", "") or row.get("content", ""))
            pub_time = str(row.get("发布时间", "") or row.get("pub_time", ""))
            source = str(row.get("文章来源", "") or row.get("source", ""))

            news_list.append({
                "title": title,
                "content": content[:200] + "..." if len(content) > 200 else content,
                "time": pub_time,
                "source": source,
                "sentiment": None,
                "reason": "",
            })

        # 4. AI 分析（失败自动兜底）
        overall, news_list = ai_analyze(news_list, str(stock_name), code)

        # 5. 清理 content 字段（AI 分析不需要返回全文）
        for n in news_list:
            if len(n.get("content", "")) > 200:
                n["content"] = n["content"][:200] + "..."

        # 6. 保存历史
        save_history(code, str(stock_name), news_list, overall["trend"])

        return jsonify({
            "stock_code": code,
            "stock_name": str(stock_name),
            "news": news_list,
            "overall": overall,
            "query_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "ai_mode": AI_CLIENT is not None,
        })

    except Exception as e:
        return jsonify({"error": f"查询失败：{str(e)}"}), 500


@app.route("/api/history", methods=["GET"])
def get_history():
    try:
        with sqlite3.connect(DB) as conn:
            rows = conn.execute(
                "SELECT id, stock_code, stock_name, query_time, overall_sentiment "
                "FROM query_history ORDER BY id DESC LIMIT 50"
            ).fetchall()

        history = []
        for row in rows:
            history.append({
                "id": row[0],
                "stock_code": row[1],
                "stock_name": row[2],
                "query_time": row[3],
                "overall_sentiment": row[4],
            })
        return jsonify(history)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/history/<int:history_id>", methods=["GET"])
def get_history_detail(history_id):
    try:
        with sqlite3.connect(DB) as conn:
            row = conn.execute(
                "SELECT id, stock_code, stock_name, query_time, news_data, overall_sentiment "
                "FROM query_history WHERE id = ?",
                (history_id,),
            ).fetchone()

        if not row:
            return jsonify({"error": "记录不存在"}), 404

        return jsonify({
            "id": row[0],
            "stock_code": row[1],
            "stock_name": row[2],
            "query_time": row[3],
            "news": json.loads(row[4]),
            "overall_sentiment": row[5],
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def save_history(code, name, news_list, sentiment):
    with sqlite3.connect(DB) as conn:
        conn.execute(
            "INSERT INTO query_history (stock_code, stock_name, query_time, news_data, overall_sentiment) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                code,
                name,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                json.dumps(news_list, ensure_ascii=False),
                sentiment,
            ),
        )


if __name__ == "__main__":
    import webbrowser
    print("=" * 50)
    print("  A股新闻查询系统 正在启动...")
    t = "DeepSeek AI 分析" if AI_CLIENT else "关键词匹配（未配置AI）"
    print(f"  分析模式：{t}")
    print("  浏览器将自动打开: http://127.0.0.1:5000")
    print("=" * 50)
    webbrowser.open("http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
