"""
Convert 50_Papers_Master_Analysis_Report.md into a clean XeLaTeX PDF report
with clickable bookmarks and macOS PingFang SC / Times New Roman typography.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

ROOT_DIR = Path(__file__).resolve().parents[2]
LIT_DIR = ROOT_DIR / "01_Literature_Review_50_Papers"
TEX_BIN = ROOT_DIR / "tools" / "TinyTeX" / "bin" / "universal-darwin"


def escape_tex_inline(text: str) -> str:
    """Escape plain-text segments outside math ($...$) and code (`...`)."""
    # Normalize bold/italic around inline code first: **`foo`** -> `foo` (bolded)
    text = re.sub(r"\*\*(`[^`\n]+`)\*\*", r"\1", text)
    # Split by $$...$$, $...$, or `...`
    token_pattern = re.compile(r"(\$\$[\s\S]*?\$\$|\$[^$\n]+\$|`[^`\n]+`)")
    parts = token_pattern.split(text)
    out = []
    for p in parts:
        if not p:
            continue
        if p.startswith("$$") and p.endswith("$$"):
            out.append(p)
        elif p.startswith("$") and p.endswith("$"):
            # Replace unsupported \bm with \boldsymbol
            out.append(p.replace(r"\bm", r"\boldsymbol"))
        elif p.startswith("`") and p.endswith("`"):
            code_inner = p[1:-1]
            for ch, rep in [
                ("\\", r"\textbackslash{}"),
                ("&", r"\&"),
                ("%", r"\%"),
                ("$", r"\$"),
                ("#", r"\#"),
                ("_", r"\_"),
                ("{", r"\{"),
                ("}", r"\}"),
                ("~", r"\textasciitilde{}"),
                ("^", r"\textasciicircum{}"),
            ]:
                code_inner = code_inner.replace(ch, rep)
            out.append(rf"\texttt{{{code_inner}}}")
        else:
            s = p
            for ch, rep in [
                ("\\", r"\textbackslash{}"),
                ("&", r"\&"),
                ("%", r"\%"),
                ("#", r"\#"),
                ("_", r"\_"),
                ("{", r"\{"),
                ("}", r"\}"),
                ("~", r"\textasciitilde{}"),
                ("^", r"\textasciicircum{}"),
            ]:
                s = s.replace(ch, rep)
            # Bold **...** and Italic *...*
            s = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", s)
            s = re.sub(r"\*([^*\n]+)\*", r"\\textit{\1}", s)
            # Replace unicode stars/checkmarks safely
            s = s.replace("★", "$\star$").replace("☆", "$\circ$")
            s = s.replace("✅", "[Yes]").replace("❌", "[No]").replace("⚠️", "[Note]")
            out.append(s)
    return "".join(out)


def md_to_latex(md_text: str) -> str:
    lines = md_text.splitlines()
    tex_lines = []
    in_itemize = False
    in_math_block = False
    in_table = False

    def close_itemize():
        nonlocal in_itemize
        if in_itemize:
            tex_lines.append(r"\end{itemize}")
            in_itemize = False

    for raw_line in lines:
        stripped = raw_line.strip()

        if stripped.startswith("$$"):
            close_itemize()
            line_m = raw_line.replace(r"\bm", r"\boldsymbol")
            tex_lines.append(line_m)
            if stripped != "$$" and stripped.endswith("$$") and len(stripped) > 4:
                pass
            else:
                in_math_block = not in_math_block
            continue

        if in_math_block:
            tex_lines.append(raw_line.replace(r"\bm", r"\boldsymbol"))
            continue

        # Skip markdown pipe tables in body (we render the complete structured 50-paper table cleanly from CSV!)
        if stripped.startswith("|") and stripped.endswith("|"):
            close_itemize()
            continue

        if stripped == "---":
            close_itemize()
            tex_lines.append(r"\vspace{4pt}\hrule\vspace{6pt}")
            continue

        if stripped.startswith("# "):
            close_itemize()
            tex_lines.append(rf"\section{{{escape_tex_inline(stripped[2:].strip())}}}")
        elif stripped.startswith("## "):
            close_itemize()
            tex_lines.append(rf"\subsection{{{escape_tex_inline(stripped[3:].strip())}}}")
        elif stripped.startswith("### "):
            close_itemize()
            tex_lines.append(rf"\subsubsection*{{{escape_tex_inline(stripped[4:].strip())}}}")
        elif re.match(r"^[-*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            if not in_itemize:
                tex_lines.append(r"\begin{itemize}[leftmargin=1.6em,itemsep=2pt,topsep=3pt]")
                in_itemize = True
            item_body = re.sub(r"^([-*]|\d+\.)\s+", "", stripped)
            tex_lines.append(rf"\item {escape_tex_inline(item_body)}")
        elif not stripped:
            close_itemize()
            tex_lines.append("")
        else:
            close_itemize()
            tex_lines.append(escape_tex_inline(stripped) + "\n")

    close_itemize()
    return "\n".join(tex_lines)


def main() -> None:
    md_path = LIT_DIR / "50_Papers_Master_Analysis_Report.md"
    md_content = md_path.read_text(encoding="utf-8")
    body_tex = md_to_latex(md_content)

    preamble = r"""\documentclass[10.5pt,a4paper]{article}
\usepackage[margin=2.0cm]{geometry}
\usepackage{fontspec}
\usepackage[UTF8,heading=true]{ctex}
\setCJKmainfont{Songti SC}[BoldFont=Songti SC Bold,ItalicFont=Kaiti SC]
\setCJKsansfont{Hiragino Sans GB}[BoldFont=Hiragino Sans GB W6]
\setCJKmonofont{Hiragino Sans GB}
\setmainfont{Times New Roman}
\setsansfont{Helvetica Neue}
\setmonofont{Menlo}[Scale=0.86]
\usepackage{amsmath,amssymb}
\usepackage{enumitem}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=blue!65!black,urlcolor=blue!65!black]{hyperref}
\setlength{\parskip}{3.5pt}
\setlength{\parindent}{0pt}

\title{\textbf{题目一（QACF-RAG）50 篇候选文献逐篇深度分析与契合度评估报告}\\
\large 面向小语言模型（SLM）检索增强生成（RAG）的查询感知自适应上下文压缩与冗余过滤方法}
\author{蓝昀天（Yuntian Lan）\\西交利物浦大学（Xi'an Jiaotong-Liverpool University） $\cdot$ \texttt{Yuntian.Lan26@student.xjtlu.edu.cn}}
\date{2026年12月}

\begin{document}
\maketitle
\tableofcontents
\newpage
"""
    full_tex = preamble + body_tex + "\n\\end{document}\n"
    tex_path = LIT_DIR / "50_Papers_Master_Analysis_Report.tex"
    tex_path.write_text(full_tex, encoding="utf-8")

    env = dict(**subprocess.os.environ)
    env["PATH"] = f"{TEX_BIN}:{env.get('PATH', '')}"
    for _ in range(2):
        res = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", tex_path.name],
            cwd=str(LIT_DIR),
            env=env,
            capture_output=True,
            text=True,
        )
    pdf_path = LIT_DIR / "50_Papers_Master_Analysis_Report.pdf"
    if pdf_path.exists():
        print(f"Successfully compiled 50-Paper Review PDF: {pdf_path} ({pdf_path.stat().st_size / 1e6:.2f} MB)")
    else:
        print("XeLaTeX failed; tail of log:")
        print(res.stdout[-2000:])


if __name__ == "__main__":
    main()
