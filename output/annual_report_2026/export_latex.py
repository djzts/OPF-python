# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: tex, esc.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
import ast,re,shutil
from pathlib import Path
root=Path(__file__).parent
out=root/'latex';(out/'figures').mkdir(exist_ok=True)
for n in ['bnl_logo.png','qce_figure.png']:shutil.copy2(root/'assets'/n,out/'figures'/n)
shutil.copy2(Path(r'E:/OneDrive - Brookhaven National Laboratory/Documents/ZZQ_bnl_files/LaTeX_files/QHD LALM ACOPF 2026/Pictures/two_stage_multiseed_convergence.pdf'),out/'figures/two_stage_multiseed_convergence.pdf')
math={'10⁻¹':r'10^{-1}','10⁻²':r'10^{-2}','10⁻³':r'10^{-3}','10⁻⁴':r'10^{-4}','10⁻⁵':r'10^{-5}','10⁻⁶':r'10^{-6}','10⁻⁷':r'10^{-7}','10⁻⁹':r'10^{-9}','r∞':r'r_\infty','r₂':r'r_2','‖h‖₂':r'\|h\|_2','Vᵢᴿ':r'V_i^R','Vᵢᴵ':r'V_i^I','Vᵢ':r'V_i','h̃ₖ(x)':r'\widetilde h_k(x)','h(xₖ)':r'h(x_k)','xₖ':r'x_k','Jₖᵀ':r'J_k^T','Jₖ':r'J_k','½xᵀFx':r'\tfrac12 x^TFx','½xᵀHₖx':r'\tfrac12 x^TH_kx','gₖᵀx':r'g_k^Tx','cᵀx':r'c^Tx','c₀':r'c_0','λₖ':r'\lambda_k','ρₖ':r'\rho_k','ρ':r'\rho','μ':r'\mu','L²':r'L^2','SL²':r'SL^2','×':r'\times','≤':r'\leq','−':r'-'}
pat=re.compile('|'.join(re.escape(k) for k in sorted(math,key=len,reverse=True)))
def tex(s):
 s=str(s);parts=[];last=0
 def esc(t):
  return ''.join({'&':r'\&','%':r'\%','_':r'\_','#':r'\#','$':r'\$','{':r'\{','}':r'\}','\n':r'\newline '}.get(c,c) for c in t)
 for m in pat.finditer(s):parts.extend([esc(s[last:m.start()]),'$'+math[m.group()]+'$']);last=m.end()
 parts.append(esc(s[last:]));return ''.join(parts)
buf=[r'''% Compile with pdfLaTeX. Run twice to update the automatic contents.
\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{newtxtext,newtxmath}
\usepackage[left=.9in,right=.9in,top=.85in,bottom=.8in]{geometry}
\usepackage{graphicx,amsmath,array,tabularx,xcolor}
\usepackage{microtype}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\renewcommand{\arraystretch}{1.25}
\setcounter{secnumdepth}{0}
\setcounter{tocdepth}{1}
\raggedbottom
\begin{document}
\begin{titlepage}
\centering
\vspace*{.35in}
\includegraphics[width=2.4in]{figures/bnl_logo.png}\par
\vspace{.5in}
{\LARGE Annual Report 2026\par}
\vspace{.15in}
{\Large Quantum Computing for Power Flow, Optimal Power Flow and State Estimation in Power Systems\par}
\vspace{.3in}
Principal Investigator: Meng Yue\par
\vspace{.2in}
Prepared for the U.S. DOE Office of Electricity\\
Advanced Grid Modeling (AGM) Program\par
\vspace{.2in}
Program Manager: Dr. Alireza Ghassemian\par
\vspace{.7in}
Prepared by\\Zhongqi Zhao\\Interdisciplinary Science Department\\Brookhaven National Laboratory\par
\vspace{.7in}
Research progress in 2026 through October 19, 2026\par
October 19, 2026
\end{titlepage}
\setcounter{page}{2}
''']
active=False;skip=False
equations=[r'\min_{x\in\mathcal X} f(x)\quad\text{subject to }h(x)=0',r'i\frac{\partial\Psi}{\partial t}=H(t)\Psi,\qquad H(t)=a(t)K+b(t)V',r'r_\infty(x)=\max_i|h_i(x)|,\qquad r_2(x)=\|h(x)\|_2',r'H_k=F+\rho_k J_k^TJ_k+\mu I',r'g_k=c+J_k^T\lambda_k+\rho_kJ_k^T[h(x_k)-J_kx_k]-\mu x_k']
ei=0
tree=ast.parse((root/'build_report.py').read_text(encoding='utf-8'))
for node in tree.body:
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='refs' for t in node.targets):
  for ref in ast.literal_eval(node.value):buf.append(tex(ref)+'\n\n')
 if not isinstance(node,ast.Expr) or not isinstance(node.value,ast.Call) or not isinstance(node.value.func,ast.Name):continue
 call=node.value;name=call.func.id
 if name not in ['page','p','heading','eq','image','table']:continue
 try:args=[ast.literal_eval(a) for a in call.args]
 except (ValueError,TypeError):continue
 if name=='page':
  active=True;skip=args[0]=='Contents'
  if skip:
   buf.append(r'\clearpage\tableofcontents'+'\n'+r'\subsection*{Abbreviations}'+'\n')
   for s in ['ACOPF: Alternating-current optimal power flow','ALM: Augmented Lagrangian method','LALM: Linearized augmented Lagrangian method','QHD: Quantum Hamiltonian Descent','QUBO: Quadratic unconstrained binary optimization','SB: Simulated bifurcation','TNC: Truncated Newton method with bounds']:buf.append(tex(s)+r'\par'+'\n')
  else:buf.append('\\clearpage\n\\section{'+tex(args[0])+'}\n')
 elif active and not skip:
  if name=='heading':buf.append('\\subsection{'+tex(args[0])+'}\n')
  elif name=='p':buf.append(('{\\small '+tex(args[0])+'\par}' if len(args)>1 else tex(args[0]))+'\n\n')
  elif name=='eq':buf.append('\\[ '+equations[ei]+' \\]\n');ei+=1
  elif name=='image':
   n=args[0].replace('two_stage_multiseed_convergence.png','two_stage_multiseed_convergence.pdf')
   buf.append('\\begin{center}\n\\includegraphics[width=\\linewidth]{figures/'+n+'}\n\\end{center}\n{\\small '+tex(args[2])+'\par}\n')
  elif name=='table':
   headers,rows=args[:2];cols=len(headers)
   buf.append('\\begingroup\\small\n\\begin{tabularx}{\\linewidth}{|'+ '|'.join([r'>{\raggedright\arraybackslash}X']*cols)+'|}\\hline\n')
   buf.append(' & '.join(r'\textbf{'+tex(s)+'}' for s in headers)+r'\\\hline'+'\n')
   for row in rows:buf.append(' & '.join(tex(s) for s in row)+r'\\\hline'+'\n')
   buf.append('\\end{tabularx}\n\\endgroup\n')
buf.append('\\end{document}\n')
(out/'main.tex').write_text(''.join(buf),encoding='utf-8')
(out/'README.txt').write_text('2026 annual report LaTeX project\nUpload this folder or ZIP to Overleaf.\nMain document: main.tex\nCompiler: pdfLaTeX\nCompile twice for the automatic table of contents.\nAll figures are included. References are embedded in main.tex.\n',encoding='utf-8')
print(out)
