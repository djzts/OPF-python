# HANDOVER-NOTE: Result processing: read experiment records, compute metrics, and generate tables, figures, or reports.
# Reading entry points: p, heading, page, eq, image.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).parent
ASSET=ROOT/'assets'
doc=Document()
sec=doc.sections[0]
sec.page_width=Inches(8.27);sec.page_height=Inches(11.69)
sec.top_margin=Inches(.85);sec.bottom_margin=Inches(.8)
sec.left_margin=sec.right_margin=Inches(.9)
sec.different_first_page_header_footer=True
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
 s=doc.styles[name];s.font.name='Times New Roman';s.font.color.rgb=RGBColor(0,0,0)
 s.font.size=Pt(11)
 s.paragraph_format.space_after=Pt(7)
 fonts=s.element.get_or_add_rPr().find(qn('w:rFonts'))
 if fonts is not None:
  for key in list(fonts.attrib):
   if 'Theme' in key:del fonts.attrib[key]
for s in doc.styles:
 for border in list(s.element.iter(qn('w:pBdr'))):border.getparent().remove(border)
doc.styles['Normal'].paragraph_format.line_spacing=1.12
doc.styles['Title'].font.size=Pt(22)
doc.styles['Heading 1'].font.size=Pt(19)
doc.styles['Heading 1'].paragraph_format.space_after=Pt(16)
doc.styles['Heading 2'].font.size=Pt(13)
doc.styles['Heading 2'].paragraph_format.space_before=Pt(12)
doc.styles['Caption'].font.size=Pt(9)
doc.styles['Caption'].font.italic=False
fp=sec.footer.paragraphs[0];fp.alignment=WD_ALIGN_PARAGRAPH.CENTER
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');fp._p.append(fld)
doc.core_properties.title='2026 Annual Report | Quantum Computing for Power Flow, Optimal Power Flow and State Estimation in Power Systems'
doc.core_properties.author='Zhongqi Zhao'
doc.core_properties.subject='Annual research progress in quantum-inspired AC optimal power flow'

def p(t,style=None):
 a=doc.add_paragraph(t,style);a.paragraph_format.widow_control=True;return a
def heading(t):doc.add_heading(t,2)
def page(t):
 doc.add_page_break();doc.add_heading(t,1)
def eq(t):
 a=p(t);a.alignment=WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.space_before=Pt(5);a.paragraph_format.space_after=Pt(10)
def image(name,width,cap):
 a=doc.add_paragraph();a.alignment=WD_ALIGN_PARAGRAPH.CENTER
 a.add_run().add_picture(str(ASSET/name),width=Inches(width));a.paragraph_format.keep_with_next=True
 p(cap,'Caption')
def table(headers,rows,widths=None):
 t=doc.add_table(rows=1, cols=len(headers));t.autofit=False
 if widths:
  for c,w in zip(t.columns,widths):c.width=Inches(w)
 for c,s in zip(t.rows[0].cells,headers):c.text=s
 for row in rows:
  for c,s in zip(t.add_row().cells,row):c.text=str(s)
 for ri,row in enumerate(t.rows):
  pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
  if ri==0:pr.append(OxmlElement('w:tblHeader'))
  for ci,c in enumerate(row.cells):
   if widths:c.width=Inches(widths[ci])
   tc=c._tc.get_or_add_tcPr()
   borders=OxmlElement('w:tcBorders')
   for side in ['top','left','bottom','right']:
    el=OxmlElement('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
   tc.append(borders)
   shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8ECF0' if ri==0 else 'FFFFFF');tc.append(shade)
   margins=OxmlElement('w:tcMar')
   for side in ['top','bottom','left','right']:
    el=OxmlElement('w:'+side);el.set(qn('w:w'),'75');el.set(qn('w:type'),'dxa');margins.append(el)
   tc.append(margins)
   for a in c.paragraphs:
    a.paragraph_format.space_after=Pt(2);a.paragraph_format.line_spacing=1.0
    if ci>0:a.alignment=WD_ALIGN_PARAGRAPH.CENTER
    for r in a.runs:r.font.size=Pt(9);r.bold=(ri==0)
 return t

# Cover follows the supplied BNL report, with project-specific attribution.
a=doc.add_paragraph();a.alignment=WD_ALIGN_PARAGRAPH.CENTER
a.paragraph_format.space_before=Pt(30);a.paragraph_format.space_after=Pt(35)
a.add_run().add_picture(str(ASSET/'bnl_logo.png'),width=Inches(2.4))
a=p('Annual Report 2026','Title');a.alignment=WD_ALIGN_PARAGRAPH.CENTER
a=p('Quantum Computing for Power Flow, Optimal Power Flow and State Estimation in Power Systems','Title');a.alignment=WD_ALIGN_PARAGRAPH.CENTER
a.runs[0].font.size=Pt(19)
for text in ['Principal Investigator: Meng Yue','Prepared for the U.S. DOE Office of Electricity\nAdvanced Grid Modeling (AGM) Program','Program Manager: Dr. Alireza Ghassemian']:
 a=p(text);a.alignment=WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.space_before=Pt(13)
a=p('Prepared by\nZhongqi Zhao\nInterdisciplinary Science Department\nBrookhaven National Laboratory');a.alignment=WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.space_before=Pt(55)
a=p('Research progress in 2026 through October 19, 2026');a.alignment=WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.space_before=Pt(45)
a=p('October 19, 2026');a.alignment=WD_ALIGN_PARAGRAPH.CENTER

page('Executive Summary')
p('This year, the project developed and evaluated a quantum-inspired optimization framework for alternating-current optimal power flow (ACOPF). The work connects nonlinear power-system equations to a quadratic Ising optimization interface and demonstrates how discrete proposals can be combined with continuous correction to recover network feasibility. The research progressed from the Quantum Week 2026 QCE paper, “Quantum Hamiltonian Descent for ACOPF,” to an expanded journal manuscript with multiple test systems, iteration comparisons, and repeated-seed experiments [1, 2].')
p('The central methodological achievement is a rectangular ACOPF formulation coupled to a linearized augmented Lagrangian method (LALM). Directly penalizing quadratic AC residuals would create fourth-order terms. Linearizing those residuals first produces a quadratic subproblem that can be unary encoded through a Quantum Hamiltonian Descent (QHD) interface. A classical simulated bifurcation (SB) solver generates candidate solutions, and the original nonlinear equations provide the feasibility checks.')
p('The QCE study established a coarse-sampling proof of concept on a 3-bus case. With 31 continuous variables and 775 logical binary variables, its best maximum-residual candidate reduced the maximum nonlinear residual from 3.2544 to 4.2145 × 10⁻⁴ without continuous post-processing. The associated Euclidean residual was 8.4882 × 10⁻⁴. This result demonstrated a workable route from AC network physics to discrete sampling and motivated continuous feasibility recovery.')
p('The journal work adds bounded truncated Newton (TNC) refinement, explicit quadratic and encoding maps, and a two-stage search-and-polish procedure. Across five test cases with 2, 3, 5, 9, and 14 buses and five random seeds per case, all 25 runs reached and finished below a Euclidean residual of 10⁻⁴. Twenty runs attained 10⁻⁵ during polishing, and 14 finished below that tighter threshold. For the 14-bus case, the median best Euclidean residual improved approximately 12.7-fold, from 1.544 × 10⁻⁴ to 1.218 × 10⁻⁵ [2, 3].')
p('A separate archived comparison showed fewer hybrid outer rounds to a maximum-residual threshold of 10⁻⁴ than optimizer steps for the continuous-only TNC baseline on each of the five cases. These are method-specific iteration measures: a hybrid round includes SB sampling and continuous refinement. The report therefore evaluates threshold attainment and feasibility quality without interpreting the counts as equal computational work.')
p('The completed experiments use classical SB execution. They establish algorithmic and software progress toward quantum-compatible power-system optimization. The 30-bus exploration identifies tighter feasibility and resource allocation as priorities for the next phase. The ACOPF formulation also provides a reusable foundation for future dedicated power-flow and state-estimation studies; the numerical achievements reported here concern ACOPF.')

page('Contents')
for text,num in [('Executive Summary',2),('1 Introduction',4),('2 Technical Foundations',5),('3 Quantum Week 2026 QCE Study',6),('4 Journal Method Development',7),('5 Repeated Seed Results',8),('5 Continued Convergence Diagnostics',9),('6 Iteration and Component Studies',10),('7 Scalability and Resource Requirements',11),('8 Project Outcomes and Future Work',12),('References',13)]:
 a=p(f'{text}\t{num}');a.paragraph_format.tab_stops.add_tab_stop(Inches(6.15),WD_ALIGN_PARAGRAPH.RIGHT);a.paragraph_format.space_after=Pt(12)
heading('Abbreviations')
for text in ['ACOPF   Alternating-current optimal power flow','ALM   Augmented Lagrangian method','LALM   Linearized augmented Lagrangian method','QHD   Quantum Hamiltonian Descent','QUBO   Quadratic unconstrained binary optimization','SB   Simulated bifurcation','TNC   Truncated Newton method with bounds']:
 p(text)

page('1 Introduction')
heading('1.1 Background and project objective')
p('Power flow, optimal power flow, and state estimation are closely related computational tasks in power-system operation. Power flow determines a network state consistent with specified injections and operating conditions. ACOPF selects an economical operating point subject to network physics and engineering limits. State estimation reconciles measurements with a network model to infer the operating state. Their common nonlinear structure makes power-system modeling a useful starting point for investigating quantum and quantum-inspired numerical methods.')
p('The project investigates how these physical models can be connected to emerging quantum optimization approaches. During 2026, the main completed technical effort focused on ACOPF. This application combines a continuous objective, nonlinear equality constraints, and bound restrictions, allowing the project to examine both model encoding and the recovery of physical feasibility in one framework.')
heading('1.2 Research approach')
p('The research addresses a concrete interface problem. Ising and QUBO solvers accept pairwise interactions among discrete variables, whereas ACOPF uses continuous voltages, generation, and branch powers. A direct augmented-Lagrangian penalty on the nonlinear equations generally exceeds quadratic order. The developed approach uses rectangular voltage coordinates and analytic residual linearization to construct a compatible quadratic proposal problem at every outer iteration [1, 2].')
p('The discrete solver operates within an evolving local search box. Its candidates are decoded and evaluated against the original network equations. The journal extension adds continuous correction before updating the outer search state. This arrangement makes the approximation explicit and enables the same physical residual definitions to be used across algorithm variants.')
heading('1.3 Progress during the reporting period')
p('The QCE paper established the formulation and a coarse 3-bus demonstration. The journal manuscript expanded the work to an explicit coefficient-level construction, nonlinear TNC refinement, state-specific multiplier handling, comparison with a continuous-only baseline, and five-seed studies on five cases. A late-stage polishing policy substantially improved aggregate residuals on the 9- and 14-bus cases. The work also explored a 30-bus model and recorded continuation controls to guide further development.')
p('The following chapters introduce the technical foundations, summarize the QCE demonstration, and present the journal developments and numerical results. The QCE and journal experiments are presented separately because their configurations and refinement policies differ. Results use the implemented residual model and its archived reference objectives.')

page('2 Technical Foundations')
heading('2.1 Rectangular ACOPF representation')
p('The network voltage at bus i is represented by real and imaginary components, Vᵢ = Vᵢᴿ + jVᵢᴵ. The decision vector includes active and reactive generation, rectangular voltages, directed branch powers, and auxiliary squared voltage and apparent-power quantities. Power-balance residuals are affine in generation and directed branch flows. Branch-flow and magnitude consistency equations are polynomials of degree at most two.')
eq('minimize f(x)    subject to h(x) = 0 and x ∈ X')
p('Here f is the stored generation-cost objective, h collects the network residuals, and X contains engineering bounds. The residual blocks include active/reactive balance, branch-flow consistency, voltage magnitude, apparent-power magnitude, and the reference bus. The implementation fixes both reference-voltage components, including a magnitude of 1 per unit. General transformer taps, phase shifts, and parallel branches require branch-specific modeling checks before extending claims to standard full-network ACOPF formulations [2].')
heading('2.2 Hamiltonian descent and the implemented solver')
p('QHD describes continuous optimization through a time-dependent Hamiltonian with kinetic and potential terms. The potential encodes the objective, and the changing balance between the terms governs exploration and localization. The underlying theoretical dynamics are commonly expressed as [4]')
eq('i ∂Ψ/∂t = H(t)Ψ,       H(t) = a(t)K + b(t)V')
p('The present software uses a QHD encoding interface and a classical SB backend to generate low-energy spin configurations, building on augmented-Lagrangian QHD and classical bifurcation methods [5, 7]. Logical spins describe the discrete model size; they are not a physical-qubit estimate. The modular Ising interface provides a point for future evaluation of alternative samplers and quantum implementations.')
heading('2.3 Feasibility and objective quality')
eq('r∞(x) = maxᵢ |hᵢ(x)|,       r₂(x) = ‖h(x)‖₂')
p('The maximum residual measures the largest equation violation, whereas the Euclidean residual aggregates violations across the model. Since r∞ ≤ r₂, the same numerical Euclidean threshold is a stronger requirement. The repeated-seed polishing study uses r₂; the archived iteration comparison uses r∞. The two measures are labeled separately throughout this report.')
p('Objective gaps are evaluated at the same iterate as the reported residual. A small or negative gap for an infeasible point is a diagnostic rather than evidence of a better feasible solution. Costs use the implemented model scale, and the residual blocks are not additionally normalized. Reported feasibility is therefore specific to the stated equations and scaling.')

page('3 Quantum Week 2026 QCE Study')
heading('3.1 Formulation and experimental design')
p('The QCE paper, “Quantum Hamiltonian Descent for ACOPF,” develops an ACOPF-to-quadratic interface using a rectangular residual model and LALM [1]. At each outer step, analytic linearization replaces nonlinear residuals with affine expressions. Squaring these affine expressions yields a quadratic penalty and avoids auxiliary variables for quadratizing fourth-order terms. A beam policy retains distinct low-energy samples, and the search box contracts following nonlinear-residual improvement.')
p('The 3-bus demonstration used 31 continuous variables, unary resolution 25, and a 775-variable QUBO. The beam width was 10, with 1,024 SB trajectories and a maximum of 10,500 SB steps per call. The search-box contraction factor was 0.9, with a minimum width of 1% of the original box. The experiment recorded 348 outer iterations and evaluated coarse decoded points without continuous post-processing.')
heading('3.2 Main numerical findings')
table(['Metric','Initial point','Selected best r∞ point'],[
 ['Maximum residual r∞','3.2544','4.2145 × 10⁻⁴'],
 ['Euclidean residual r₂','4.1218','8.4882 × 10⁻⁴'],
 ['Iteration index','0','248'],
 ['Objective reference gap','Not informative at zero load','−0.165%']], [2.4,1.8,2.25])
p('Table 1. QCE coarse-sampling results. The selected point minimizes the recorded maximum residual; it is not the final iterate. Source: [1].','Caption')
p('The maximum residual crossed 10⁻¹, 10⁻², and 10⁻³ at iteration indices 30, 90, and 215, respectively. Load recovery preceded full equation recovery: active load was within 0.01% of the target by iteration 89. The best Euclidean residual, 7.2779 × 10⁻⁴, occurred at index 247, one iteration before the best maximum-residual point. These paired diagnostics distinguish load, cost, and nonlinear feasibility.')
image('qce_figure.png',6.4,'Figure 1. Coarse QHD-SB trajectory in the QCE study: objective and load, reference-state distance, nonlinear residuals, and search-box contraction. Adapted from [1].')
p('This demonstration established that the quadratic interface can produce useful low-residual candidates. Its remaining coarse-grid residuals motivated the continuous correction and polishing developments in the journal work.')

page('4 Journal Method Development')
heading('4.1 Explicit quadratic construction')
p('The journal manuscript makes the coefficient map and approximation stages explicit [2]. At outer iterate xₖ, the true residual is replaced in the proposal objective by h̃ₖ(x) = h(xₖ) + Jₖ(x − xₖ), where Jₖ is the analytic Jacobian. With generation objective f(x) = ½xᵀFx + cᵀx + c₀, the local quadratic coefficients are')
eq('Hₖ = F + ρₖJₖᵀJₖ + μI')
eq('gₖ = c + Jₖᵀλₖ + ρₖJₖᵀ[h(xₖ) − Jₖxₖ] − μxₖ')
p('The resulting proposal objective is ½xᵀHₖx + gₖᵀx plus a constant. The multiplier λₖ, penalty ρₖ, and proximal weight μ connect the local model to the outer iteration. Convex generation costs and positive μ give a positive-definite continuous surrogate Hessian. The original ACOPF remains nonlinear and nonconvex.')
heading('4.2 Encoding and nonlinear correction')
p('Bounded coordinates are mapped into a local normalized box and unary encoded. At resolution r, each coordinate has r + 1 valid levels represented by r binary variables. Ordering penalties encourage valid strings; decoded samples are checked before use. Search-box contraction improves physical grid spacing at fixed encoding size.')
p('The principal extension is bounded TNC refinement on the original nonlinear augmented-Lagrangian objective. Starting from a decoded proposal, TNC uses an analytic gradient and the original engineering bounds. This correction can move away from the coarse grid and reduces the mismatch between the local surrogate and the nonlinear AC equations. Multiplier updates and acceptance diagnostics use the corrected point.')
p('For a multi-state beam, each parent carries its own primal point and multiplier vector. Candidate prefiltering by SB energy is followed by nonlinear evaluation, bounded refinement of a selected prefix, and feasibility-aware ranking. Beam width and the number of refined candidates are separate controls, allowing the implementation to balance search breadth and continuous correction.')
heading('4.3 Two-stage search and polishing')
p('Stage 1 runs the original search until its convergence rule, 100-round no-improvement rule, or 2,000-round cap is reached. Stage C preserves the current primal point, multipliers, dual step, and search window. It fixes ρ = 4096, ranks candidates by Euclidean residual, and executes exactly 30 additional outer rounds with early stopping disabled. SB proposals and nonlinear TNC refinement remain active; generation cost remains in the inner objective.')
p('The two-stage design separates the task of finding a promising search state from late feasibility improvement. Its evaluation records both best attainment and endpoint residuals, making nonmonotone polishing behavior visible.')

page('5 Repeated Seed Results')
heading('5.1 Design and threshold attainment')
p('The expanded study covers MATPOWER-style 2-, 3-, 5-, 9-, and 14-bus cases [6] with seeds 101, 202, 303, 404, and 505. It reuses the completed original-stage histories for 5, 9, and 14 buses and adds original-stage runs for 2 and 3 buses. Reused histories are treated as continuations rather than independent additional trials. Each completed search receives the same 30-round C polishing stage [2, 3].')
table(['Case','Stage 1 hits\n10⁻⁴','C hits\n10⁻⁴','C hits\n10⁻⁵','C final\n≤ 10⁻⁵'],[
 ['2 buses','5/5','5/5','5/5','5/5'],['3 buses','5/5','5/5','5/5','3/5'],['5 buses','5/5','5/5','5/5','4/5'],['9 buses','1/5','5/5','5/5','2/5'],['14 buses','0/5','5/5','0/5','0/5'],['Total','16/25','25/25','20/25','14/25']], [1.25,1.3,1.3,1.3,1.3])
p('Table 2. Threshold counts for r₂ = ‖h‖₂. A hit means attainment at least once within the indicated stage. All 25 C endpoints also satisfy 10⁻⁴. Sources: [2, 3].','Caption')
p('All runs satisfied r₂ ≤ 10⁻⁴ on the first added C round. These rounds follow the completed original searches, whose median lengths were 92, 158, 506, 185, and 178 rounds for the five cases in ascending size. The first-round result therefore characterizes polishing from prepared states.')
heading('5.2 Residual quality and the 14 bus improvement')
table(['Case','Stage 1 best','C best','C final'],[
 ['2 buses','8.932 × 10⁻⁶','7.401 × 10⁻⁷','1.043 × 10⁻⁶'],['3 buses','2.201 × 10⁻⁶','1.066 × 10⁻⁶','1.621 × 10⁻⁶'],['5 buses','3.244 × 10⁻⁶','3.613 × 10⁻⁶','5.770 × 10⁻⁶'],['9 buses','1.407 × 10⁻⁴','6.831 × 10⁻⁶','1.050 × 10⁻⁵'],['14 buses','1.544 × 10⁻⁴','1.218 × 10⁻⁵','1.643 × 10⁻⁵']], [1.35,1.7,1.7,1.7])
p('Table 3. Medians across five per-run r₂ values. Best and final statistics are computed separately. C statistics exclude inherited history. Sources: [2, 3].','Caption')
p('For 14 buses, the median best residual improved by approximately 12.7 times. Per-seed minima were 1.055 × 10⁻⁵ to 1.281 × 10⁻⁵; final residuals were 1.474 × 10⁻⁵ to 1.817 × 10⁻⁵. Final reference-cost gaps were 0.0027% to 0.0040%. Thus every seed achieved repeatable 10⁻⁵-scale accuracy and met 10⁻⁴, while remaining above the stricter 10⁻⁵ cutoff. The 5-bus case already had small residuals before polishing and shows no improvement in median best residual.')

page('5 Continued Convergence Diagnostics')
image('two_stage_multiseed_convergence.png',6.4,'Figure 2. Per-round Euclidean residuals for the 3-, 5-, 9-, and 14-bus cases, with five seeds each. Diamonds mark each run’s first C round; thick segments show polishing. Horizontal thresholds are 10⁻⁴ and 10⁻⁵. The horizontal range differs by case. Source: [2].')
heading('5.3 Interpretation of the trajectories')
p('The convergence histories show the transition from the original search to the polishing stage without smoothing or replacing the data with best-so-far envelopes. The 9- and 14-bus trajectories exhibit a marked reduction when polishing begins for seeds that remain above the Euclidean threshold after Stage 1. The 9-bus seed-505 history is longer and already reaches 10⁻⁴ before the switch. The 3- and 5-bus results show small but nonmonotone residuals during continued refinement.')
p('The distinction between best and final attainment is operationally relevant. Although all 20 runs on 2, 3, 5, and 9 buses reach 10⁻⁵ during C, six of these finish above it. Recording the best feasible candidate alongside the current iterate is therefore useful for solution reporting. All 25 runs retain the less stringent 10⁻⁴ criterion at the endpoint.')
heading('5.4 Controls for the polishing policy')
p('A separate control runs the C policy from scratch with the same five cases and seeds, fixed ρ = 4096, residual-only ranking, and the original stopping rules. None of those 25 runs reaches r₂ ≤ 10⁻⁴. Together with the two-stage results, this supports using C after an initial search has established a suitable state.')
p('A frozen 14-bus seed-202 checkpoint provides a more local comparison. Thirty extra rounds of the original policy, a widened-window policy, and C achieve best r₂ values of 3.587 × 10⁻⁴, 3.618 × 10⁻⁴, and 1.274 × 10⁻⁵, respectively. C meets 10⁻⁴ in all 30 added rounds. Across-seed matched continuations and separate ranking/penalty changes would further identify the mechanisms behind the improvement [3].')

page('6 Iteration and Component Studies')
heading('6.1 Comparison with continuous TNC')
p('The archived continuous-only baseline uses the same initial centers, rectangular residual model, and engineering bounds as the corresponding width-1 hybrid runs. It applies TNC to a sequence of nonlinear penalty objectives without multipliers or a proximal term. The baseline uses seven increasing penalties and analytic gradients. A central-difference check of its residual Jacobian on all five cases found a largest absolute entrywise discrepancy of 7.53 × 10⁻⁹ [2].')
table(['Case','TNC steps to\nr∞ ≤ 10⁻⁴','Hybrid rounds to\nr∞ ≤ 10⁻⁴','TNC best r∞','Hybrid best r∞'],[
 ['2 buses',77,67,'3.901 × 10⁻⁶','4.957 × 10⁻⁶'],['3 buses',131,103,'3.423 × 10⁻⁶','2.563 × 10⁻⁶'],['5 buses',319,90,'3.860 × 10⁻⁶','5.854 × 10⁻⁶'],['9 buses',559,66,'2.682 × 10⁻⁶','4.582 × 10⁻⁵'],['14 buses',463,67,'3.693 × 10⁻⁶','3.302 × 10⁻⁵']], [1.0,1.35,1.35,1.3,1.45])
p('Table 4. Archived procedure-level comparison. Counts are one-based and use method-specific update units. These trajectories are separate from the two-stage five-seed experiment. Source: [2].','Caption')
p('The hybrid reaches the primary threshold in fewer recorded outer rounds on every case. At 10⁻⁵, the baseline reaches the target on all five cases, while these archived hybrid trajectories reach it on 2, 3, and 5 buses. One hybrid round includes a discrete solve and TNC correction; one baseline step is a TNC update. The result is a favorable threshold-attainment pattern for the tested hybrid procedure, with no inference of hardware speedup or equal work per iteration.')
heading('6.2 Beam width and continuous correction')
table(['14 bus configuration','Best r∞','First round at 10⁻⁴'],[
 ['Width 10 without refinement','6.213 × 10⁻¹','Not reached'],['Width 1 with refinement','3.302 × 10⁻⁵','67'],['Width 2 with refinement','3.596 × 10⁻⁵','66'],['Width 5 with refinement','6.801 × 10⁻⁴','Not reached'],['Width 10 with refinement','6.797 × 10⁻⁴','Not reached']], [3.2,1.6,1.65])
p('Table 5. Selected 14-bus beam and refinement configurations. Refinement allocations and driver paths differ. Source: [2].','Caption')
p('The tested narrow beams recover feasibility effectively. Increasing beam width does not automatically improve the result, particularly when refinement effort does not grow proportionally. The comparison highlights continuous nonlinear correction as a central part of the practical solver and motivates a matched refinement-budget study.')

page('7 Scalability and Resource Requirements')
heading('7.1 Model and encoding dimensions')
p('For B buses, G generators, and A directed branch arcs, the implemented formulation has n = 2G + 3B + 3A continuous variables and m = 3B + 3A + 2 equality residuals. Unary resolution r gives L = rn logical spins. Tight reference-voltage bounds do not remove those variables from the encoded model [2].')
table(['Case','Continuous variables','Logical spins at r = 25'],[
 ['3 buses',31,775],['14 buses',172,4300],['30 buses',348,8700]], [1.7,2.25,2.5])
p('Table 6. Encoding dimensions. The 30-bus value is an illustrative common-resolution count; actual resolution varies by configuration. Sources: [1, 2].','Caption')
p('The dense SB coupling matrix requires storage proportional to L². Propagating S trajectories requires state storage proportional to SL, and each dense coupling update scales with SL². A wider beam can also require more inner solves per outer round. These dimensions make allocation among resolution, trajectories, beam width, and refinement an important implementation question. Physical-qubit requirements would additionally depend on the chosen quantum architecture and encoding realization.')
heading('7.2 Thirty bus exploration')
p('The archived 30-bus study reduced the best maximum residual from 1.117 × 10⁻² under the original width-1 configuration to 1.120 × 10⁻³ with feasibility-first ranking. A checkpoint continuation reached 9.562 × 10⁻⁴. These records demonstrate improvement on the larger model and identify further feasibility recovery as the next scaling target. The continuation belongs to an existing trajectory rather than an independent replicate.')
p('A newer experiment starts from a different seed-303 float64 checkpoint after 328 rounds, with ρ = 4096 already active. Thirty-round continuations under the original ranking and residual-only ranking achieve best Euclidean residuals of 2.55723 × 10⁻² and 2.55744 × 10⁻². Both remain above 10⁻⁴. These Euclidean results are kept separate from the archived maximum-residual values because the starting histories and configurations differ [3].')
heading('7.3 Priorities for scaling')
p('The present 30-bus experiments define the performance achieved under the tested configurations and budgets. The records do not establish that resource limits caused the plateau. The next study should vary grid resolution, candidate-refinement allocation, penalty schedules, and continuation length while recording individual residual blocks. This will distinguish insufficient search precision from model conditioning and ranking effects.')
p('A continuous quadratic solver in the same outer loop would also provide a direct comparison for the SB proposal stage. Such a control would retain the same residual linearization and correction while varying the inner proposal mechanism, complementing the existing complete-procedure TNC comparison.')

page('8 Project Outcomes and Future Work')
heading('8.1 Research products and annual achievements')
p('The year’s work produced a QCE paper on QHD for ACOPF and an expanded journal manuscript in preparation [1, 2]. The technical progression includes the rectangular residual formulation, an explicit quadratic and unary/Ising construction, a modular classical SB implementation, original-model TNC correction, and a tested two-stage polishing procedure. The experiment archive provides report files, seed-level result tables, and configuration snapshots linked through an experiment index [3].')
p('The principal numerical achievement is repeatable Euclidean feasibility at 10⁻⁴ across all 25 tested small-case runs, accompanied by 10⁻⁵ attainment in 20 runs. The 14-bus improvement and the checkpoint controls provide concrete evidence that preparing a search state and then emphasizing residual reduction is useful in this implementation. The 30-bus exploration establishes the next development target.')
heading('8.2 Next phase of ACOPF development')
p('The next phase should prioritize matched continuation controls across seeds and a continuous quadratic proposal solver within the same ALM loop. Separate ranking and penalty changes will clarify the role of the C intervention. Additional comparisons should match refinement allocations across beam widths and preserve both best and final iterates. For the larger cases, residual-block diagnostics and controlled resolution studies will guide resource allocation.')
p('Network-model validation should compare branch-specific admittances, transformer taps, phase shifts, parallel branches, reference-bus conventions, and cost scaling against a standard ACOPF implementation. This step will support broader interpretation of residual thresholds and objective gaps. Future quantum-backend work should report encoding validity, physical resource requirements, and output quality using the same nonlinear checks.')
heading('8.3 Power flow and state estimation extensions')
p('The implemented AC residual and Jacobian infrastructure provides a foundation for a dedicated power-flow solver with specified injections and appropriate bus-type treatment. A future study can reuse the local quadratic construction while adjusting the objective and variable set to the power-flow task. Evaluation should compare solved voltage states and residuals with established power-flow solutions over multiple operating conditions.')
p('For state estimation, a proposed extension is a weighted least-squares measurement objective with voltage and network constraints. Measurement Jacobians, covariance weighting, observability, and bad-data handling will require dedicated development. Numerical validation should assess estimation error and measurement consistency under controlled noise and missing-data scenarios. These extensions are future project directions; the completed results in this report evaluate ACOPF.')
heading('8.4 Conclusions')
p('The project has established a concrete route from nonlinear AC network models to a quadratic discrete optimization interface and demonstrated repeatable feasibility recovery through classical simulation. The combination of formulation, software, and controlled numerical records provides a practical basis for the next phase of quantum-compatible power-system optimization research.')

page('References')
refs=[
'[1] Z. Zhao, D. Lin, T. Zhao, X. Chen, M. Korkali, J. Wang, and M. Yue, “Quantum Hamiltonian Descent for ACOPF,” paper prepared for IEEE Quantum Week / International Conference on Quantum Computing and Engineering (QCE), 2026. Report source: July 8, 2026 manuscript version.',
'[2] Z. Zhao, X. Chen, M. Korkali, and M. Yue, “Rectangular AC Optimal Power Flow through Linearized Augmented Lagrangian and QHD-Inspired Simulated Bifurcation,” journal manuscript in preparation, 2026. Report source: manuscript incorporating the October 2026 polishing studies.',
'[3] OPF-python-SC project experiment archive, “OPF experiment results — 2026-10-14,” reports/EXPERIMENT_INDEX.md, source snapshot 88d32bb. Supporting reports: two_stage_C_20261012, multiseed_C_20261007, 14bus_threshold_seed202_20261005, and 30bus_AC_20261013. Repository: https://github.com/djzts/OPF-python-SC.',
'[4] J. Leng, E. Hickman, J. Li, and X. Wu, “Quantum Hamiltonian Descent,” arXiv:2303.01471, 2023.',
'[5] M. Li, L. Fan, and Z. Han, “Quantum Hamiltonian Descent Based Augmented Lagrangian Method for Constrained Nonconvex Nonlinear Optimization,” in IEEE International Conference on Quantum Computing and Engineering (QCE), vol. 02, pp. 139–144, 2025.',
'[6] R. D. Zimmerman, C. E. Murillo-Sánchez, and R. J. Thomas, “MATPOWER: Steady-state operations, planning, and analysis tools for power systems research and education,” IEEE Transactions on Power Systems, vol. 26, no. 1, pp. 12–19, 2011.',
'[7] H. Goto, K. Endo, M. Suzuki, Y. Sakai, T. Kanao, Y. Hamakawa, R. Hidaka, M. Yamasaki, and K. Tatsumura, “High-performance combinatorial optimization based on classical mechanics,” Science Advances, vol. 7, no. 6, eabe7953, 2021.'
]
for text in refs:p(text)
heading('Research record')
p('The QCE and journal results represent successive algorithm configurations. The QCE experiment evaluates coarse candidates without continuous correction; the journal results include TNC refinement and later polishing. The archived iteration study uses maximum residuals, and the two-stage study uses Euclidean residuals. These distinctions are retained in the tables and captions to support reproducible interpretation.')
doc.save(ROOT/'Quantum_Computing_Power_Systems_Annual_Report_2026.docx')
print(ROOT/'Quantum_Computing_Power_Systems_Annual_Report_2026.docx')
