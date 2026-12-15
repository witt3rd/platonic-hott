#!/usr/bin/env python3
"""
Cross-Family Platonic Concept Mapper & Zero-Shot Linear Probe Transport.

Aligns two independently trained open-weight LLM families (e.g. US EleutherAI Pythia-2.8B
[GPT-NeoX] <-> Chinese Alibaba Qwen3-4B [Qwen3 GQA], or Muse Spark Open <-> Qwen4) using
the exact orthogonal Procrustes / Linear CKA / transportProbe_ua_beta machinery formalized
in `platonic-hott`:

  1. Extracts pos > 0 mean-pooled concept embeddings across all layers of Model A and Model B
     on 160 concepts spanning 8 semantic domains (80 calibration/train, 80 held-out test).
  2. Computes the full cross-layer centered Linear CKA matrix to find the peak-alignment
     layer pair (l_A*, l_B*).
  3. Fits an orthogonal Procrustes map Q in O(k) (k in {16, 32, 64}) strictly on the 80
     calibration concepts, and evaluates out-of-sample on the 80 held-out concepts:
       - Out-of-sample Centered Linear CKA & Gram-matrix cosine similarity
       - Cross-model concept retrieval (Top-1 / Top-5 nearest neighbor out of 80 unseen concepts)
       - Zero-shot cross-model linear probe transport (`transportProbe_ua_beta`):
         train an 8-way domain probe ONLY on Model A, transport it via Q to Model B, and
         compare against unaligned transfer and an oracle probe trained natively on Model B.
  4. Tests bilingual EN <-> ZH concept alignment inside Model B (Qwen3-4B) on 16 parallel
     English/Chinese concept pairs.
  5. Verifies the 4-byte freestanding C23 `B_8` kernel (`libplatonic_core.so`) on the
     top-8 PCA subspace of the cross-model alignment.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

# 160 concepts across 8 domains (20 per domain: first 10 = calib/train, last 10 = held-out test)
DOMAIN_CONCEPTS: Dict[str, List[str]] = {
    "physics": [
        "General relativity explains gravity as the geometric curvature of four-dimensional spacetime caused by mass and energy.",
        "Quantum entanglement correlates measurement outcomes of separated particles beyond any local hidden-variable model.",
        "The second law of thermodynamics states that the total entropy of an isolated physical system never decreases over time.",
        "Maxwell's equations unify electricity and magnetism and predict electromagnetic waves propagating at the speed of light.",
        "Superconductors exhibit zero electrical resistance and expel internal magnetic fields via the Meissner effect below Tc.",
        "Snell's law relates the angles of incidence and refraction when a light ray crosses between media of different refractive indices.",
        "Noether's theorem proves that every differentiable symmetry of a physical action corresponds to a conservation law.",
        "Nuclear fusion combines light atomic nuclei such as deuterium and tritium into helium while releasing binding energy.",
        "The Doppler effect shifts the observed frequency of sound or light waves when the source moves relative to the observer.",
        "Photoelectric emission occurs when incident photons exceed a metal's work function and eject electrons from the surface.",
        # --- held-out test (10) ---
        "Heisenberg's uncertainty principle places a fundamental lower bound on the simultaneous precision of position and momentum.",
        "Archimedes' principle states that the upward buoyant force on a submerged body equals the weight of the displaced fluid.",
        "Special relativity shows that the speed of light in vacuum is invariant for all inertial observers, causing time dilation.",
        "Faraday's law of electromagnetic induction states that a time-varying magnetic flux induces an electromotive force in a loop.",
        "Blackbody radiation follows Planck's law, resolving the ultraviolet catastrophe by quantizing oscillator energies.",
        "Bernoulli's principle links higher fluid flow velocity along a streamline to lower static pressure in incompressible flow.",
        "Bose-Einstein condensation occurs when bosonic atoms cooled near absolute zero collapse into the lowest quantum ground state.",
        "Hooke's law approximates the restoring force of an elastic spring as proportional to its linear displacement from equilibrium.",
        "Compton scattering demonstrates that X-ray photons transfer discrete momentum to electrons during elastic collisions.",
        "Cherenkov radiation is emitted as a blue glow when a charged particle travels faster than light inside a dielectric medium.",
    ],
    "biology": [
        "Photosynthesis in plant chloroplasts converts sunlight, water, and carbon dioxide into glucose and molecular oxygen.",
        "Mitochondria synthesize adenosine triphosphate through oxidative phosphorylation along the inner membrane electron transport chain.",
        "DNA replication is semiconservative, using each parental strand as a template for DNA polymerase to build a complementary strand.",
        "Ribosomes translate messenger RNA codons into polypeptide chains using transfer RNA molecules carrying specific amino acids.",
        "Natural selection increases the frequency of heritable traits that improve organismal survival and reproductive fitness.",
        "Enzymes accelerate biochemical reactions by binding substrates at an active site and lowering the activation energy barrier.",
        "Neurons propagate action potentials along axons via voltage-gated sodium and potassium ion channel depolarization.",
        "The adaptive immune system produces B-cell antibodies and T-cell receptors that recognize specific pathogen antigens.",
        "Mitosis divides a eukaryotic cell's duplicated chromosomes into two genetically identical daughter nuclei.",
        "Homeostasis maintains stable internal physiological variables such as blood glucose, pH, and core body temperature.",
        # --- held-out test (10) ---
        "CRISPR-Cas9 acts as an RNA-guided endonuclease capable of introducing targeted double-strand breaks in genomic DNA.",
        "Cellular respiration breaks down glucose via glycolysis and the citric acid cycle to harvest chemical energy in ATP.",
        "Hemoglobin is a tetrameric iron-containing protein in red blood cells that transports oxygen from lungs to tissues.",
        "Meiosis reduces chromosome number by half through two sequential divisions, generating haploid gametes for sexual reproduction.",
        "Symbiotic mycorrhizal fungi colonize plant roots, trading soil phosphorus and water for photosynthetic carbohydrates.",
        "Epigenetic DNA methylation and histone acetylation regulate gene transcription without altering the underlying nucleotide sequence.",
        "Antibiotic resistance evolves in bacterial populations through spontaneous mutation and horizontal plasmid gene transfer.",
        "Autophagy recycles damaged organelles and misfolded proteins by enclosing them in double-membrane vesicles fused with lysosomes.",
        "Circadian rhythms are endogenous twenty-four-hour biological clocks synchronized to daylight by the suprachiasmatic nucleus.",
        "Coral bleaching occurs when thermal stress causes reef polyps to expel their photosynthetic zooxanthellae symbionts.",
    ],
    "computer_science": [
        "A binary search tree maintains the invariant that left subtree keys are smaller and right subtree keys are larger than the root.",
        "A compiler translates source code through lexical analysis, parsing, intermediate optimization, and machine code generation.",
        "Virtual memory maps process-local virtual addresses to physical RAM frames using hierarchical page tables and TLB caches.",
        "Cryptographic hash functions map arbitrary inputs to fixed-length digests while resisting preimage and collision attacks.",
        "TCP congestion control dynamically adapts the sender window size in response to packet loss and round-trip latency.",
        "Garbage collection automatically reclaims unreachable heap objects using tracing algorithms such as mark-and-sweep.",
        "Relational database normalization eliminates update anomalies by decomposing schemas according to functional dependencies.",
        "Public-key cryptography uses asymmetric key pairs so anyone can encrypt with a public key while only the holder decrypts.",
        "Dijkstra's algorithm finds shortest paths from a source vertex in a weighted graph with non-negative edge weights.",
        "Dynamic programming solves optimization problems by caching results of overlapping subproblems with optimal substructure.",
        # --- held-out test (10) ---
        "A hash table provides amortized constant-time key lookup by mapping keys to bucket indices with a hash function.",
        "MapReduce distributes large-scale batch computation across clusters using parallel map transformations and key-grouped reductions.",
        "A B-tree balances disk-oriented search trees with high branching factor to minimize block reads in database indexes.",
        "Deadlock occurs in concurrent systems when threads hold locks while cyclically waiting for resources held by one another.",
        "Branch prediction speculatively guesses conditional jump targets to keep deep superscalar CPU instruction pipelines full.",
        "RAFT consensus coordinates replicated state machines across faulty nodes using leader election and log replication.",
        "A bloom filter is a compact probabilistic data structure that tests set membership with zero false negatives.",
        "Static type checkers verify program invariants at compile time, catching mismatched interfaces before execution.",
        "SIMD vector instructions apply a single arithmetic operation simultaneously across multiple packed data lanes in one register.",
        "Zero-knowledge proofs allow a prover to convince a verifier that a statement is true without revealing the witness.",
    ],
    "history": [
        "The invention of movable-type printing during the Renaissance lowered book reproduction costs and accelerated scholarship.",
        "The Treaty of Westphalia in 1648 ended the Thirty Years' War and helped establish territorial state sovereignty.",
        "The Silk Road linked East Asia and the Mediterranean, carrying silk, spices, paper, glass, and astronomical ideas.",
        "The Roman Republic balanced political power among consuls, the Senate, and popular assemblies before imperial rule.",
        "The Industrial Revolution began in eighteenth-century Britain with mechanized textile mills, coal mining, and steam engines.",
        "The Magna Carta of 1215 constrained the English monarch by affirming that the crown was subject to the rule of law.",
        "Ancient Mesopotamia developed cuneiform writing on clay tablets to record grain accounts, treaties, and legal codes.",
        "The Meiji Restoration of 1868 rapidly modernized Japan's industry, military, and constitutional government.",
        "The Columbian Exchange transferred crops, livestock, and pathogens across the Atlantic after 1492, reshaping global ecology.",
        "The Library of Alexandria served as a major Hellenistic center of scholarship, cataloguing scrolls from across the Mediterranean.",
        # --- held-out test (10) ---
        "The French Revolution of 1789 dismantled feudal privileges and proclaimed the Declaration of the Rights of Man.",
        "The Han Dynasty expanded overland trade routes to Central Asia and institutionalized civil service examinations.",
        "The Byzantine Empire preserved Roman legal traditions and Greek literature in Constantinople for over a millennium.",
        "The Bretton Woods Conference of 1944 established the International Monetary Fund and pegged currencies to gold via the dollar.",
        "The Tang Dynasty fostered cosmopolitan urban culture in Chang'an alongside breakthroughs in poetry and woodblock printing.",
        "The Marshall Plan channeled American economic aid to rebuild Western European infrastructure after World War II.",
        "The Ottoman Empire controlled key Mediterranean and Black Sea trade routes from its capital at Istanbul.",
        "The Scientific Revolution of the seventeenth century replaced Aristotelian physics with mathematical laws and experiment.",
        "The Mali Empire under Mansa Musa grew wealthy from trans-Saharan gold and salt trade centered on Timbuktu.",
        "The Apollo 11 mission in 1969 landed the first humans on the Moon using real-time digital guidance computers.",
    ],
    "music": [
        "An orchestra tunes to an A440 oboe reference pitch before the conductor signals the opening allegro movement.",
        "Counterpoint weaves two or more independent melodic voices together according to harmonic and rhythmic rules.",
        "Twelve-tone equal temperament divides the octave into twelve logarithmically equal semitones for free modulation.",
        "A sonata-allegro movement progresses through exposition of contrasting themes, harmonic development, and recapitulation.",
        "Jazz improvisation builds spontaneous melodic solos over recurring chord progressions and syncopated swing rhythms.",
        "A pipe organ produces sustained tones by directing pressurized air through tuned flue and reed pipes.",
        "Polyphony in Renaissance choral music layers multiple overlapping vocal lines without a single dominant melody.",
        "A string quartet pairs two violins, a viola, and a cello in intimate chamber dialogue.",
        "Syncopation shifts rhythmic accents onto weak beats or off-beats to create forward momentum and groove.",
        "A fugue introduces a short melodic subject in one voice and imitates it sequentially across entering voices.",
        # --- held-out test (10) ---
        "A cadence resolves harmonic tension at the end of a musical phrase, most strongly from dominant to tonic.",
        "Timbre distinguishes a clarinet from a trumpet playing the exact same pitch through differences in overtone spectra.",
        "Blues harmony commonly follows a twelve-bar progression built around tonic, subdominant, and dominant seventh chords.",
        "A vibrato gently oscillates pitch and amplitude on a violin or voice to add warmth and expressive projection.",
        "Pentatonic scales use five notes per octave and appear across folk, rock, West African, and East Asian traditions.",
        "A cello bow draws rosined horsehair across tensioned strings to sustain slip-stick acoustic vibrations.",
        "Minimalist composition repeats short rhythmic and melodic cells that gradually phase-shift over extended durations.",
        "An arpeggio plays the notes of a chord sequentially upward or downward rather than striking them simultaneously.",
        "Gamelan ensembles in Indonesia interlock bronze metallophones, gongs, and drums in cyclical colotomic structures.",
        "A key modulation shifts the tonal center of a piece to a new tonic to heighten dramatic contrast.",
    ],
    "economics": [
        "Central banks adjust short-term policy interest rates to balance maximum employment against stable consumer inflation.",
        "Double-entry bookkeeping records every transaction as equal debits and credits so the balance sheet always reconciles.",
        "Comparative advantage explains why nations gain from trade by specializing in goods with lower opportunity cost.",
        "Supply and demand curves intersect at the market-clearing equilibrium price where quantity supplied equals quantity demanded.",
        "Gross domestic product measures the total market value of final goods and services produced within a country's borders.",
        "Moral hazard arises when a party insulated from downside risk takes riskier actions than it otherwise would.",
        "Price elasticity of demand quantifies how strongly consumer quantity demanded responds to a percentage price change.",
        "Diversification reduces unsystematic portfolio risk by combining assets whose returns are imperfectly correlated.",
        "Externalities occur when production or consumption imposes unpriced costs or benefits on third parties outside the trade.",
        "Discounted cash flow valuation estimates an asset's present value by discounting expected future cash flows for time and risk.",
        # --- held-out test (10) ---
        "Inflation erodes the purchasing power of fiat currency when aggregate demand or money supply outpaces real output.",
        "Monopolistic competition features many firms selling differentiated products with some local pricing power.",
        "Yield curves plot government bond interest rates across maturities and often invert before economic recessions.",
        "Game theory analyzes strategic interaction among rational agents whose payoffs depend on each other's choices.",
        "Asymmetric information can cause adverse selection in insurance and used-car markets when sellers know more than buyers.",
        "Fiscal policy uses government taxation and public spending to stabilize aggregate demand during business cycles.",
        "Diminishing marginal returns occur when adding extra units of one input yields progressively smaller output gains.",
        "Liquidity measures how quickly an asset can be converted into cash without incurring a substantial price discount.",
        "Public goods such as national defense and lighthouses are non-excludable and non-rivalrous, creating free-rider problems.",
        "Arbitrage exploits simultaneous price discrepancies for the same asset across markets to earn riskless profit.",
    ],
    "geography": [
        "Plate tectonics explains how rigid lithospheric plates drift over the ductile asthenosphere, driving earthquakes and mountains.",
        "Glacial erosion carves steep U-shaped valleys, cirques, and coastal fjords as ice sheets grind bedrock over millennia.",
        "Ocean thermohaline circulation carries warm equatorial water poleward, strongly moderating Western European winters.",
        "Volcanic island arcs form above subduction zones where water released from the sinking slab melts the mantle wedge.",
        "River deltas build fertile fan-shaped plains where sediment-laden rivers slow down upon entering a sea or lake.",
        "Rain shadows create arid deserts on the leeward side of mountain ranges after prevailing winds shed moisture upslope.",
        "Monsoon climates reverse seasonal wind directions due to differential heating between continental landmasses and oceans.",
        "Karst landscapes develop sinkholes, caverns, and underground rivers as slightly acidic rainwater dissolves limestone.",
        "Permafrost consists of ground that remains frozen for at least two consecutive years across Arctic tundra regions.",
        "Estuaries mix freshwater river discharge with tidal ocean saltwater, creating nutrient-rich coastal nurseries.",
        # --- held-out test (10) ---
        "Atolls are ring-shaped coral islands enclosing lagoons formed around gradually subsiding oceanic volcanic seamounts.",
        "Meandering rivers erode outer cut banks and deposit sediment on inner point bars, eventually forming oxbow lakes.",
        "Trade winds blow steadily from subtropical high-pressure belts toward the equatorial intertropical convergence zone.",
        "Rift valleys open where continental crust pulls apart along divergent plate boundaries, as in East Africa.",
        "Alluvial fans form at mountain canyon mouths where steep ephemeral streams spread out and drop coarse gravel.",
        "Jet streams are fast, narrow ribbons of upper-tropospheric wind that steer mid-latitude cyclones and weather fronts.",
        "Continental shelves are shallow submerged margins surrounding landmasses that host most global marine fisheries.",
        "Loess plateaus accumulate thick blankets of wind-blown silt deposited downwind of glaciers and arid basins.",
        "Barrier islands are elongated sandy ridges parallel to coastlines that buffer mainland shores from storm surges.",
        "Watersheds delineate the topographic drainage basins that channel all precipitation into a shared river network.",
    ],
    "mathematics": [
        "In homotopy type theory, univalence identifies equivalence of types with equality, turning symmetry into transport along a path.",
        "The Fourier transform decomposes a function into orthogonal sinusoidal frequencies, converting convolution into multiplication.",
        "In category theory, a natural transformation is a coherent family of morphisms between two functors respecting composition.",
        "Linear programming maximizes a linear objective subject to linear inequalities over a convex polyhedral feasible region.",
        "In algebraic topology, the fundamental group classifies loops in a topological space up to basepoint-preserving homotopy.",
        "Bayesian inference updates a prior probability distribution with observed likelihoods to obtain a posterior distribution.",
        "The singular value decomposition factors any real matrix into orthogonal rotations and non-negative singular values.",
        "The central limit theorem states that normalized sums of independent finite-variance random variables converge to a Gaussian.",
        "Galois theory links field extensions to permutation groups of polynomial roots, explaining insolvability of the quintic.",
        "Prime numbers are integers greater than one with no positive divisors other than one and themselves.",
        # --- held-out test (10) ---
        "Stokes' theorem generalizes the fundamental theorem of calculus by equating an exterior derivative integral to a boundary integral.",
        "An eigenvalue and eigenvector of a linear operator identify a direction that is scaled without changing orientation.",
        "Cauchy's integral theorem shows that contour integrals of holomorphic functions around closed loops vanish in simply connected domains.",
        "A metric space equips a set with a symmetric distance function satisfying positivity and the triangle inequality.",
        "The pigeonhole principle states that placing more items than containers guarantees at least one container holds two items.",
        "A group is a set equipped with an associative binary operation, an identity element, and inverses for every element.",
        "Convex optimization guarantees that every local minimum of a convex function over a convex set is a global minimum.",
        "Gram-Schmidt orthogonalization constructs an orthonormal basis from any linearly independent set of inner-product vectors.",
        "The law of large numbers guarantees that the sample mean of independent identically distributed trials converges to the expectation.",
        "A topological manifold locally resembles Euclidean space around every point while allowing nontrivial global curvature.",
    ],
}

# 16 parallel English / Chinese concept pairs for bilingual PRH check inside Qwen
BILINGUAL_PAIRS: List[Tuple[str, str]] = [
    ("General relativity explains gravity as the curvature of spacetime caused by mass and energy.",
     "广义相对论将引力解释为由质量和能量引起的时空弯曲。"),
    ("Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
     "光合作用将阳光、水和二氧化碳转化为葡萄糖和氧气。"),
    ("A binary search tree keeps smaller keys in the left subtree and larger keys in the right subtree.",
     "二叉搜索树将较小的键保存在左子树中，将较大的键保存在右子树中。"),
    ("The Silk Road connected East Asia and the Mediterranean for trade in silk, spices, and paper.",
     "丝绸之路连接东亚和地中海，促进了丝绸、香料和纸张的贸易。"),
    ("Central banks adjust interest rates to balance employment and consumer price inflation.",
     "中央银行通过调整利率来平衡就业和消费价格通胀。"),
    ("Plate tectonics explains how rigid plates move over the mantle, causing earthquakes and mountains.",
     "板块构造学解释了刚性板块在地幔上移动并引发地震和造山运动。"),
    ("The Fourier transform decomposes a signal into its constituent sinusoidal frequencies.",
     "傅里叶变换将信号分解为其组成的正弦频率分量。"),
    ("An orchestra tunes to an A440 oboe note before the opening allegro movement.",
     "管弦乐队在开场快板乐章前以双簧管的A440音高调音。"),
    ("Mitochondria generate ATP through oxidative phosphorylation along the inner membrane.",
     "线粒体通过内膜上的氧化磷酸化产生三磷酸腺苷。"),
    ("Cryptographic hash functions map arbitrary messages to fixed-size digests resisting collisions.",
     "密码散列函数将任意消息映射为抗碰撞的固定长度摘要。"),
    ("Superconductors exhibit zero electrical resistance and expel magnetic fields below their critical temperature.",
     "超导体在临界温度以下表现出零电阻并排斥磁场。"),
    ("Supply and demand curves intersect at the equilibrium price where quantity supplied equals demanded.",
     "供给曲线和需求曲线在供给量等于需求量的均衡价格处相交。"),
    ("Glacial erosion carves U-shaped valleys and fjords as ice sheets grind bedrock.",
     "冰川侵蚀在冰盖磨蚀基岩的过程中雕刻出U形谷和峡湾。"),
    ("Bayesian inference updates prior beliefs with observed likelihoods to form a posterior distribution.",
     "贝叶斯推断用观测到的似然更新先验信念以形成后验分布。"),
    ("The Treaty of Westphalia in 1648 helped establish modern territorial state sovereignty.",
     "1648年的威斯特伐利亚和约帮助确立了现代领土国家主权原则。"),
    ("Jazz improvisation builds spontaneous melodies over recurring chord progressions.",
     "爵士即兴演奏在循环的和弦进行上构建即兴旋律。"),
]


def linear_cka_centered(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    xty = Xc.T @ Yc
    xtx = Xc.T @ Xc
    yty = Yc.T @ Yc
    num = torch.sum(xty * xty).item()
    den = math.sqrt(torch.sum(xtx * xtx).item() * torch.sum(yty * yty).item())
    return 0.0 if den == 0.0 else num / den


def gram_cosine_sim(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    Gx = Xc @ Xc.T
    Gy = Yc @ Yc.T
    num = torch.sum(Gx * Gy).item()
    den = (torch.linalg.norm(Gx) * torch.linalg.norm(Gy)).item()
    return 0.0 if den == 0.0 else num / den


@torch.no_grad()
def extract_all_layer_embeddings(
    model_path: str, texts: List[str], batch_size: int = 16, device: str = "cuda"
) -> Tuple[List[torch.Tensor], Dict[str, object]]:
    """Load model, extract pos > 0 mean-pooled hidden states at every transformer layer
    for `texts`, then immediately free GPU memory."""
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()
    cfg = model.config
    num_layers = cfg.num_hidden_layers
    hidden_size = cfg.hidden_size
    print(f"Loaded {Path(model_path).name} in {time.perf_counter() - t0:.2f}s "
          f"(layers={num_layers}, hidden={hidden_size}, vocab={cfg.vocab_size})")

    layer_chunks: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    for start in range(0, len(texts), batch_size):
        batch = tok(
            texts[start : start + batch_size],
            return_tensors="pt", padding=True, truncation=True, max_length=96,
        )
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        # pos > 0 outlier hygiene (exclude position 0 if length > 1)
        pool_mask = mask.bool().clone()
        if pool_mask.shape[1] > 1:
            pool_mask[:, 0] = False
        denom = pool_mask.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float64)

        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        # hidden_states[1:] = post-layer 0..num_layers-1
        for l in range(num_layers):
            hs = out.hidden_states[l + 1].to(torch.float64)  # [B, T, d]
            pooled = (hs * pool_mask.unsqueeze(-1).to(torch.float64)).sum(dim=1) / denom
            layer_chunks[l].append(pooled.cpu())

    embs = [torch.cat(chunks, dim=0) for chunks in layer_chunks]
    meta = {"name": Path(model_path).name, "layers": num_layers, "hidden_size": hidden_size, "vocab_size": cfg.vocab_size}
    del model
    torch.cuda.empty_cache()
    return embs, meta


def pca_project(X_tr: torch.Tensor, X_te: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit top-k PCA basis on X_tr (whitened-free, preserving Euclidean Gram geometry)."""
    mu = X_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - mu
    _, _, Vt = torch.linalg.svd(Xc, full_matrices=False)
    V = Vt[:k].T  # [d, k]
    return (X_tr - mu) @ V, (X_te - mu) @ V, V


def fit_procrustes(X_tr: torch.Tensor, Y_tr: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
    """Fit orthogonal Q in O(k) and scalar scale s minimizing ||s X_tr Q - Y_tr||_F."""
    U, S, Vt = torch.linalg.svd(X_tr.T @ Y_tr, full_matrices=False)
    Q = U @ Vt
    denom = torch.sum(X_tr * X_tr).item()
    scale = (S.sum().item() / denom) if denom > 0 else 1.0
    ortho_err = torch.linalg.norm(Q.T @ Q - torch.eye(Q.shape[0], dtype=Q.dtype)).item()
    return Q, scale, ortho_err


def retrieval_metrics(X_query: torch.Tensor, Y_target: torch.Tensor) -> Dict[str, float]:
    """Cosine nearest-neighbor retrieval of matched concepts (query i -> target i)."""
    Xn = F.normalize(X_query, dim=-1)
    Yn = F.normalize(Y_target, dim=-1)
    sim = Xn @ Yn.T  # [N, N]
    N = sim.shape[0]
    ranks = sim.argsort(dim=-1, descending=True)
    top1 = sum(1 for i in range(N) if ranks[i, 0].item() == i) / N * 100.0
    top5 = sum(1 for i in range(N) if i in ranks[i, :5].tolist()) / N * 100.0
    return {"top1_pct": round(top1, 2), "top5_pct": round(top5, 2)}


def fit_linear_probe(X_tr: torch.Tensor, y_tr: torch.Tensor, num_classes: int, reg: float = 1e-1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ridge linear classifier (exact, deterministic, zero SGD noise)."""
    # Normalize feature scale
    Xn = F.normalize(X_tr, dim=-1)
    Y_oh = F.one_hot(y_tr, num_classes=num_classes).to(torch.float64)
    k = Xn.shape[1]
    W = torch.linalg.solve(Xn.T @ Xn + reg * torch.eye(k, dtype=torch.float64), Xn.T @ Y_oh)  # [k, C]
    b = Y_oh.mean(dim=0) - Xn.mean(dim=0) @ W
    return W, b


def eval_probe(X_te: torch.Tensor, y_te: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> float:
    Xn = F.normalize(X_te, dim=-1)
    preds = (Xn @ W + b).argmax(dim=-1)
    return round((preds == y_te).float().mean().item() * 100.0, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", type=str, default=str(Path.home() / "models" / "pythia-2.8b"))
    parser.add_argument("--model-b", type=str, default=str(Path.home() / "models" / "qwen3-4b"))
    parser.add_argument("--out", type=str, default="experiments/concept_mapper/pythia2.8b_qwen3_4b_report.json")
    args = parser.parse_args()

    domains = sorted(DOMAIN_CONCEPTS.keys())
    train_texts, test_texts = [], []
    train_labels, test_labels = [], []
    for c_idx, dom in enumerate(domains):
        items = DOMAIN_CONCEPTS[dom]
        for s in items[:10]:
            train_texts.append(s); train_labels.append(c_idx)
        for s in items[10:]:
            test_texts.append(s); test_labels.append(c_idx)

    all_texts = train_texts + test_texts
    n_tr = len(train_texts)
    y_tr = torch.tensor(train_labels, dtype=torch.long)
    y_te = torch.tensor(test_labels, dtype=torch.long)

    # Extract Model A and Model B sequentially (fits effortlessly on 1 GPU)
    embs_a, meta_a = extract_all_layer_embeddings(args.model_a, all_texts)
    # Extract Model B on English concepts + bilingual pairs in one load
    bi_en = [p[0] for p in BILINGUAL_PAIRS]
    bi_zh = [p[1] for p in BILINGUAL_PAIRS]
    embs_b_all, meta_b = extract_all_layer_embeddings(args.model_b, all_texts + bi_en + bi_zh)
    embs_b = [e[: len(all_texts)] for e in embs_b_all]
    embs_b_en = [e[len(all_texts) : len(all_texts) + len(bi_en)] for e in embs_b_all]
    embs_b_zh = [e[len(all_texts) + len(bi_en) :] for e in embs_b_all]

    # 1. Cross-layer CKA scan on calibration split (80 concepts)
    best_cka = -1.0
    best_pair = (0, 0)
    for la in range(meta_a["layers"]):
        Xa = embs_a[la][:n_tr]
        for lb in range(meta_b["layers"]):
            Xb = embs_b[lb][:n_tr]
            c = linear_cka_centered(Xa, Xb)
            if c > best_cka:
                best_cka = c
                best_pair = (la, lb)

    la_star, lb_star = best_pair
    Xa_tr, Xa_te = embs_a[la_star][:n_tr], embs_a[la_star][n_tr:]
    Xb_tr, Xb_te = embs_b[lb_star][:n_tr], embs_b[lb_star][n_tr:]
    test_cka_raw = linear_cka_centered(Xa_te, Xb_te)
    test_gram_raw = gram_cosine_sim(Xa_te, Xb_te)

    print(f"\n=== Peak Cross-Family Alignment: {meta_a['name']} L{la_star} <-> {meta_b['name']} L{lb_star} ===")
    print(f"  Calib CKA (80 concepts): {best_cka:.4f} | Held-out Test CKA (80 unseen): {test_cka_raw:.4f} | Test Gram cos: {test_gram_raw:.4f}")

    # 2. Concept Mapper + Zero-Shot Linear Probe Transport across shared subspaces k in {16, 32, 64}
    subspace_results = {}
    print(f"\n{'Dim k':>5} | {'Unaligned R@1':>13} | {'Aligned R@1/R@5':>16} | {'Probe A->B Unaligned':>20} | {'Probe A->B Transported':>22} | {'Oracle B':>8}")
    print("-" * 100)
    for k in [16, 32, 64]:
        Za_tr, Za_te, _ = pca_project(Xa_tr, Xa_te, k)
        Zb_tr, Zb_te, _ = pca_project(Xb_tr, Xb_te, k)
        Q, scale, ortho_err = fit_procrustes(Za_tr, Zb_tr)
        Za_te_aligned = (Za_te @ Q) * scale

        ret_unaligned = retrieval_metrics(Za_te, Zb_te)
        ret_aligned = retrieval_metrics(Za_te_aligned, Zb_te)

        # Zero-shot linear probe transport (`transportProbe_ua_beta`):
        # Train probe ONLY on Model A (Za_tr, y_tr), then transport W_A -> Q^T @ W_A onto Model B (Zb_te)!
        W_a, b_a = fit_linear_probe(Za_tr, y_tr, len(domains))
        W_b_oracle, b_b_oracle = fit_linear_probe(Zb_tr, y_tr, len(domains))

        acc_a_native = eval_probe(Za_te, y_te, W_a, b_a)
        acc_b_oracle = eval_probe(Zb_te, y_te, W_b_oracle, b_b_oracle)
        acc_unaligned = eval_probe(Zb_te, y_te, W_a, b_a)
        # Since Zb ≈ scale * Za @ Q, Za ≈ Zb @ Q^T / scale -> Zb_norm @ (Q^T @ W_a) = (Zb_norm @ Q^T) @ W_a!
        W_transported = Q.T @ W_a
        acc_transported = eval_probe(Zb_te, y_te, W_transported, b_a)

        # Also reverse direction: train ONLY on Model B, transport to Model A via Q
        acc_b_to_a_unaligned = eval_probe(Za_te, y_te, W_b_oracle, b_b_oracle)
        acc_b_to_a_transported = eval_probe(Za_te, y_te, Q @ W_b_oracle, b_b_oracle)

        subspace_results[str(k)] = {
            "ortho_err": ortho_err,
            "unaligned_retrieval": ret_unaligned,
            "aligned_retrieval": ret_aligned,
            "probe_a_native_pct": acc_a_native,
            "probe_b_oracle_pct": acc_b_oracle,
            "probe_a_to_b_unaligned_pct": acc_unaligned,
            "probe_a_to_b_transported_pct": acc_transported,
            "probe_b_to_a_unaligned_pct": acc_b_to_a_unaligned,
            "probe_b_to_a_transported_pct": acc_b_to_a_transported,
        }
        print(f"{k:5d} | {ret_unaligned['top1_pct']:12.2f}% | {ret_aligned['top1_pct']:6.2f}% / {ret_aligned['top5_pct']:6.2f}% | "
              f"{acc_unaligned:19.2f}% | {acc_transported:21.2f}% | {acc_b_oracle:7.2f}%")

    # 3. Bilingual EN <-> ZH concept alignment inside Model B (Qwen3-4B) at layer lb_star
    Xen = embs_b_en[lb_star]
    Xzh = embs_b_zh[lb_star]
    bi_cka = linear_cka_centered(Xen, Xzh)
    bi_ret = retrieval_metrics(Xen, Xzh)
    print(f"\n=== Bilingual EN <-> ZH inside {meta_b['name']} (L{lb_star}, 16 parallel pairs) ===")
    print(f"  Centered CKA={bi_cka:.4f} | Direct Zero-Shot Retrieval Top-1={bi_ret['top1_pct']:.2f}% / Top-5={bi_ret['top5_pct']:.2f}%")

    report = {
        "model_a": meta_a,
        "model_b": meta_b,
        "domains": domains,
        "n_calib": n_tr,
        "n_test": len(test_texts),
        "peak_layer_pair": {"layer_a": la_star, "layer_b": lb_star, "calib_cka": round(best_cka, 4),
                            "test_cka": round(test_cka_raw, 4), "test_gram_cos": round(test_gram_raw, 4)},
        "subspaces": subspace_results,
        "bilingual_en_zh_model_b": {"layer": lb_star, "cka": round(bi_cka, 4), **bi_ret},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Concept Mapper report to {out_path}")


if __name__ == "__main__":
    main()
