"""Generate the original bilingual demo corpus (PDF, DOCX, MD, TXT) + provenance.

All documents produced by this script are original educational/fictional demo
documents created specifically for the Semantic Document Search Engine project.
They are NOT real academic publications or official university brochures.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PROJECT_ROOT / "data" / "demo"
FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"

GENERATED_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
PROJECT_ORIGIN = "Original demo document authored locally for Semantic Document Search Engine"
PROJECT_LICENSE = "MIT"


# ---------------------------------------------------------------------------
# PDF documents (multi-page, with running headers/footers to test cleaning)
# ---------------------------------------------------------------------------

PDF_DOCUMENTS: List[Dict[str, object]] = [
    {
        "filename": "northbridge_ai_data_msc_en.pdf",
        "title": "Northbridge Institute of Technology (Fictional) - MSc in AI & Large-Scale Data Analytics",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "en",
        "subject": "Fictional graduate program handbook for AI and Big Data",
        "pages": [
            (
                "Program Overview and Academic Mission",
                [
                    "Northbridge Institute of Technology is a fictional institution created for this demonstration corpus. "
                    "Its two-year Master of Science in Artificial Intelligence and Large-Scale Data Analytics prepares "
                    "graduate students to design, evaluate, and deploy intelligent software systems that operate on "
                    "massive heterogeneous datasets.",
                    "The curriculum balances mathematical rigor with applied systems engineering. During the first "
                    "semester, students strengthen their foundations in multivariate probability, convex optimization, "
                    "statistical inference, and scalable Python programming. Rather than treating machine learning "
                    "algorithms as opaque tools, courses emphasize error analysis, reproducibility, and experimental validation.",
                    "A distinctive feature of the program is its dual focus on modern neural network architectures "
                    "and distributed data infrastructure. Graduates typically pursue roles as machine learning engineers, "
                    "data scientists, information retrieval specialists, or doctoral researchers in natural language processing "
                    "and computer vision."
                ],
            ),
            (
                "Core Curriculum, Laboratories, and Capstone Thesis",
                [
                    "Mandatory modules span Deep Learning and Representation Learning, Natural Language Processing with "
                    "Transformers, Distributed Data Processing with Apache Spark, Information Retrieval and Vector Databases, "
                    "and Statistical Learning Theory. Laboratory sessions run on shared GPU clusters where students benchmark "
                    "model latency, memory footprint, and retrieval quality.",
                    "Elective tracks allow candidates to specialize in either Scalable Analytics Engineering or Multilingual "
                    "Language Technologies. In the third semester, teams collaborate with fictional industrial partners on a "
                    "six-month applied research studio focused on forecasting, recommendation engines, or document understanding.",
                    "The fourth semester is dedicated to a supervised Capstone Thesis worth 30 ECTS credits. Students must "
                    "submit a reproducible codebase, an automated evaluation benchmark, and a scientific report defending "
                    "their methodological choices and limitations before an academic jury."
                ],
            ),
            (
                "Admissions Requirements, Tuition, and Career Support",
                [
                    "Applicants must hold a bachelor's degree in computer science, applied mathematics, statistics, or a "
                    "closely related quantitative field. Strong candidates demonstrate prior coursework in linear algebra, "
                    "algorithms, and databases, along with a technical portfolio on GitHub highlighting independent projects.",
                    "English proficiency at CEFR level B2 or higher is mandatory; proof may be provided through IELTS 6.5, "
                    "TOEFL iBT 88, or equivalent documentation. GRE scores are optional and do not outweigh research potential "
                    "or software craftsmanship.",
                    "Annual tuition for this fictional program is 4,200 EUR for EU residents and 9,800 EUR for international "
                    "non-EU students. Merit-based fellowships cover 50% to 100% of tuition fees for top-ranked applicants. "
                    "Dedicated career advisors organize mock technical interviews and alumni mentoring workshops."
                ],
            ),
        ],
    },
    {
        "filename": "institut_lumiere_master_ia_fr.pdf",
        "title": "Institut Lumière (Fictif) - Master Apprentissage Automatique et Données Massives",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "fr",
        "subject": "Brochure pédagogique fictive de Master IA et Big Data",
        "pages": [
            (
                "Présentation Générale du Master",
                [
                    "L'Institut Lumière des Sciences Numériques est un établissement fictif conçu exclusivement pour ce "
                    "corpus de démonstration. Son Master Informatique, parcours Apprentissage Automatique et Données "
                    "Massives, forme en deux ans des ingénieurs et chercheurs capables de concevoir des solutions d'intelligence "
                    "artificielle fiables, interprétables et déployables à grande échelle.",
                    "La formation s'appuie sur une approche progressive mêlant mathématiques appliquées, algorithmique avancée "
                    "et traitement de volumes massifs d'informations. Les étudiants apprennent à nettoyer des corpus bruités, "
                    "à construire des pipelines de données reproductibles et à évaluer objectivement la qualité prédictive "
                    "ou la pertinence documentaire de leurs modèles.",
                    "Une attention particulière est portée à la sobriété numérique et à la mesure des biais statistiques. "
                    "Les projets collectifs encouragent la documentation rigoureuse des hypothèses, des limites et des protocoles "
                    "de test afin de répondre aux exigences des laboratoires de recherche et des équipes industrielles."
                ],
            ),
            (
                "Unités d'Enseignement et Projets Pratiques",
                [
                    "Le socle commun comprend les UE suivantes : Apprentissage Supervisé et Non Supervisé, Réseaux de Neurones "
                    "Profonds, Traitement Automatique des Langues, Architectures Big Data avec Apache Spark et Hadoop, "
                    "Recherche d'Information Sémantique et Systèmes de Recommandation.",
                    "Au cours du troisième semestre, chaque étudiant réalise un projet intégrateur évalué sur la reproductibilité "
                    "du code, la pertinence des expérimentations et la clarté du rapport scientifique. Des séminaires hebdomadaires "
                    "présentent des sujets tels que le RAG (Retrieval-Augmented Generation), la compression de modèles et "
                    "l'optimisation de l'inférence sur processeur CPU.",
                    "Le dernier semestre est consacré à un stage obligatoire de cinq à six mois en entreprise ou en laboratoire "
                    "académique. Ce stage donne lieu à la rédaction d'un mémoire technique et à une soutenance orale devant un jury."
                ],
            ),
            (
                "Modalités d'Admission et Débouchés",
                [
                    "Le programme est accessible aux titulaires d'une licence en informatique, mathématiques appliquées ou "
                    "sciences des données. La sélection s'effectue sur dossier académique, lettre de motivation et portfolio "
                    "de projets techniques. La maîtrise du français (niveau B2 minimum) et la capacité à lire la littérature "
                    "scientifique en anglais sont attendues.",
                    "Les frais d'inscription annuels fictifs s'élèvent à 250 EUR pour les étudiants ressortissants de l'Union "
                    "européenne et à 3 770 EUR pour les candidats internationaux hors UE, hors exonérations partielles sur critères "
                    "d'excellence académique.",
                    "Les diplômés occupent des postes de Data Scientist, Ingénieur Machine Learning, Ingénieur NLP, Architecte "
                    "Données ou poursuivent un doctorat en intelligence artificielle, fouille de textes ou systèmes distribués."
                ],
            ),
        ],
    },
    {
        "filename": "alpine_cybersecurity_msc_en.pdf",
        "title": "Alpine Polytechnic (Fictional) - MSc in Cybersecurity & Distributed Trust",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "en",
        "subject": "Fictional graduate handbook for cybersecurity and cryptography",
        "pages": [
            (
                "Mission and Threat Landscape",
                [
                    "Alpine Polytechnic is a fictional engineering school created for this demo repository. The MSc in "
                    "Cybersecurity and Distributed Trust trains specialists who protect critical digital infrastructure, "
                    "enterprise networks, and cloud applications against modern adversaries.",
                    "Students examine attack surfaces across operating systems, web platforms, containerized microservices, "
                    "and identity providers. Emphasis is placed on defense-in-depth engineering, verifiable cryptographic "
                    "guarantees, and structured incident response rather than ad-hoc patching.",
                    "Hands-on exercises take place in isolated virtual cyber ranges where teams simulate ransomware triage, "
                    "network intrusion forensics, log correlation, and secure configuration hardening under realistic constraints."
                ],
            ),
            (
                "Technical Modules and Cryptography Labs",
                [
                    "Core coursework covers Applied Cryptography (AES-GCM, TLS 1.3, SHA-256 hashing, public-key infrastructure), "
                    "Zero-Trust Network Architecture, Offensive Security and Penetration Testing, Malware Reverse Engineering, "
                    "and Security Operations Center (SOC) Automation.",
                    "A dedicated seminar addresses privacy engineering, regulatory compliance under GDPR, threat modeling, "
                    "and secure software supply chains including dependency auditing and signed container artifacts.",
                    "In the final semester, students complete an industry internship or thesis project on topics such as "
                    "anomaly detection in authentication logs, post-quantum key exchange benchmarks, or hardened Kubernetes policies."
                ],
            ),
            (
                "Eligibility and Career Outcomes",
                [
                    "Admission requires a bachelor's degree in computer science, networks, telecommunications, or software "
                    "engineering with solid proficiency in Linux administration, TCP/IP networking, and at least one systems "
                    "language such as C, Go, or Python.",
                    "Graduates typically join organizations as Security Engineers, Penetration Testers, SOC Analysts, "
                    "Cloud Security Architects, or Cryptographic Implementation Reviewers. Annual tuition is 6,500 EUR "
                    "in this fictional handbook, with limited assistantships available for laboratory maintenance."
                ],
            ),
        ],
    },
    {
        "filename": "ecole_rhone_cloud_devops_fr.pdf",
        "title": "École Supérieure du Rhône (Fictive) - Mastère Architecture Cloud & DevOps",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "fr",
        "subject": "Guide fictif de spécialisation cloud computing et DevOps",
        "pages": [
            (
                "Objectifs Pédagogiques et Systèmes Distribués",
                [
                    "L'École Supérieure du Rhône est une institution fictive créée pour tester la recherche multilingue. "
                    "Son Mastère Architecture Cloud, Systèmes Distribués et DevOps forme des ingénieurs capables d'orchestrer "
                    "des plateformes logicielles résilientes, automatisées et observables à haute disponibilité.",
                    "Le cursus couvre les principes de scalabilité horizontale, de tolérance aux pannes, de répartition de charge "
                    "et de gestion des coûts d'infrastructure (FinOps). Les travaux dirigés mettent l'accent sur l'automatisation "
                    "de bout en bout et la reproductibilité des environnements entre le développement et la production."
                ],
            ),
            (
                "Outils Clés : Conteneurs, CI/CD et Observabilité",
                [
                    "Les étudiants maîtrisent Docker, l'orchestration avec Kubernetes, l'infrastructure as code grâce à Terraform "
                    "et Ansible, ainsi que la mise en place de pipelines CI/CD automatisés incluant tests unitaires, analyse "
                    "statique de code et scan de vulnérabilités des images conteneurisées.",
                    "Un module dédié à l'observabilité enseigne la collecte de métriques avec Prometheus, la visualisation sur "
                    "Grafana, la journalisation centralisée et le traçage distribué afin de diagnostiquer rapidement les "
                    "dégradations de latence ou les pannes en cascade. Une option en alternance est ouverte dès la première année."
                ],
            ),
        ],
    },
    {
        "filename": "guide_recherche_information_fr.pdf",
        "title": "Fondamentaux de la Recherche d'Information Moderne",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "fr",
        "subject": "Note technique pédagogique sur BM25, embeddings et évaluation RI",
        "pages": [
            (
                "De l'Index Inversé au Modèle BM25 Okapi",
                [
                    "La recherche d'information (RI) consiste à identifier et classer les documents ou passages les plus "
                    "pertinents d'une collection en réponse à une requête utilisateur. L'approche lexicale classique repose "
                    "sur un index inversé associant chaque terme normalisé à la liste des documents où il apparaît.",
                    "BM25 Okapi améliore le schéma TF-IDF en introduisant une saturation de la fréquence d'un terme "
                    "(paramètre k1, souvent fixé autour de 1.5) et une normalisation par la longueur du document "
                    "(paramètre b, typiquement 0.75). BM25 excelle lorsque la requête contient des acronymes, des noms propres "
                    "ou du vocabulaire technique exact.",
                    "Sa principale limite réside dans le fossé lexical (vocabulary mismatch) : si un document utilise des "
                    "synonymes, des reformulations ou une autre langue que la requête, un moteur purement lexical échoue "
                    "à attribuer un score pertinent au passage concerné."
                ],
            ),
            (
                "Recherche Sémantique Dense et Recherche Hybride",
                [
                    "La recherche sémantique encode requêtes et passages dans un espace vectoriel continu à l'aide de modèles "
                    "neuronaux de type bi-encoder. En normalisant les vecteurs à la norme L2, la similarité cosinus équivaut "
                    "exactement au produit scalaire, calculable efficacement avec une bibliothèque comme FAISS (IndexFlatIP).",
                    "Un score de similarité cosinus élevé indique une proximité géométrique des représentations vectorielles, "
                    "mais ne constitue jamais une probabilité calibrée de pertinence absolue.",
                    "La recherche hybride combine les forces complémentaires des signaux lexicaux et denses. Une méthode robuste "
                    "est la Reciprocal Rank Fusion (RRF), qui fusionne les rangs selon 1 / (k + rang) avec une constante k "
                    "(souvent 60), évitant ainsi les distorsions d'échelle entre les scores BM25 non bornés et la similarité cosinus."
                ],
            ),
            (
                "Métriques d'Évaluation Standard en RI",
                [
                    "L'évaluation quantitative repose sur un ensemble de requêtes de test et des jugements de pertinence "
                    "(qrels) annotés par des experts ou des annotateurs de référence. Precision@K mesure la fraction des K "
                    "premiers résultats réellement pertinents, tandis que Recall@K mesure la part des documents pertinents "
                    "retrouvés parmi les K premiers.",
                    "Mean Reciprocal Rank (MRR) évalue la capacité du système à placer rapidement un premier résultat pertinent "
                    "en tête de liste : il vaut la moyenne de 1 / rang du premier document pertinent. Enfin, Normalized "
                    "Discounted Cumulative Gain (nDCG@K) gère la pertinence graduée (0, 1, 2) et pénalise logarithmiquement "
                    "les documents très pertinents classés trop bas."
                ],
            ),
        ],
    },
    {
        "filename": "nlp_transformers_primer_en.pdf",
        "title": "Introduction to Transformer Models and Multilingual Sentence Embeddings",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "en",
        "subject": "Educational primer on transformers, bi-encoders, and MiniLM",
        "pages": [
            (
                "Self-Attention and Contextual Language Representations",
                [
                    "Transformer architectures replaced sequential recurrence with multi-head self-attention, enabling parallel "
                    "training and direct modeling of long-range dependencies between tokens. Models such as BERT learn rich "
                    "contextual representations where a word's vector adapts dynamically to the surrounding sentence.",
                    "Unlike static embeddings such as Word2Vec, contextual encoders distinguish polysemous terms and capture "
                    "syntactic nuance. However, running a full cross-encoder over every query-document pair at retrieval time "
                    "is computationally expensive for large document collections."
                ],
            ),
            (
                "Bi-Encoders, Contrastive Learning, and Multilingual Alignment",
                [
                    "Sentence Transformers adopt a siamese bi-encoder architecture trained with contrastive or distillation "
                    "objectives so semantically equivalent sentences map close together in a fixed-dimensional space. "
                    "Because passage embeddings are precomputed offline, online query latency drops to a single forward pass "
                    "plus fast vector similarity lookup.",
                    "The paraphrase-multilingual-MiniLM-L12-v2 model aligns 50+ languages—including English and French—into "
                    "a shared 384-dimensional vector space. Through knowledge distillation from a larger multilingual teacher "
                    "model, it achieves competitive cross-lingual retrieval accuracy while running comfortably on standard CPU hardware."
                ],
            ),
            (
                "Chunking Trade-Offs and Deployment Latency",
                [
                    "Dense bi-encoders enforce a maximum input sequence length (typically 128 to 256 tokens for MiniLM). "
                    "Splitting long PDFs into sentence-aligned overlapping chunks prevents silent truncation and helps isolate "
                    "specific answers with exact page references.",
                    "When deploying locally on CPU without a GPU, caching normalized embeddings on disk and avoiding unnecessary "
                    "re-encoding of unchanged documents drastically reduces startup time. Techniques such as INT8 quantization "
                    "or batch size tuning further reduce GPU or RAM pressure during large-scale encoding workloads."
                ],
            ),
        ],
    },
]


# ---------------------------------------------------------------------------
# DOCX documents
# ---------------------------------------------------------------------------

DOCX_DOCUMENTS: List[Dict[str, object]] = [
    {
        "filename": "helios_robotics_vision_msc_en.docx",
        "title": "Helios University (Fictional) - MSc in Robotics, Autonomous Systems & Computer Vision",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "en",
        "pages": [
            (
                "Program Overview",
                [
                    "Helios University is a fictional university created solely for demonstration. Its MSc in Robotics, "
                    "Autonomous Systems, and Computer Vision bridges perception algorithms, mechanical control, and real-time "
                    "embedded software for drones, mobile robots, and industrial manipulators.",
                    "Students work in multidisciplinary teams combining sensor fusion, probabilistic localization, and "
                    "reinforcement learning in physics simulators before transferring policies to physical prototypes."
                ],
            ),
            (
                "Key Technical Courses",
                [
                    "Mandatory courses include Robot Operating System 2 (ROS2) middleware, Simultaneous Localization and "
                    "Mapping (SLAM), 3D Computer Vision and Depth Estimation, Optimal Control Theory, and Embedded Edge AI "
                    "for low-power compute modules.",
                    "A dedicated seminar reviews safety certification, human-robot interaction, and ethical guidelines for "
                    "autonomous navigation in public environments. Capstone projects frequently integrate LiDAR point clouds "
                    "with camera streams for robust obstacle avoidance."
                ],
            ),
        ],
    },
    {
        "filename": "universite_sud_bioinformatique_fr.docx",
        "title": "Université du Sud (Fictive) - Master Bio-informatique et Données Génomiques",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "fr",
        "pages": [
            (
                "Présentation du Parcours Bio-informatique",
                [
                    "L'Université de la Méditerranée-Sud est un établissement fictif créé pour ce portfolio technique. "
                    "Le Master Bio-informatique et Science des Données Génomiques forme des spécialistes à l'interface de la "
                    "biologie moléculaire, des biostatistiques et de l'apprentissage automatique appliqué à la santé.",
                    "Les étudiants apprennent à traiter des données de séquençage haut débit (RNA-seq, variants génétiques), "
                    "à construire des pipelines reproductibles sous Snakemake et à modéliser des biomarqueurs prédictifs "
                    "pour la médecine de précision."
                ],
            ),
            (
                "Enjeux Éthiques et Protection des Données de Santé",
                [
                    "Étant donné la sensibilité extrême des dossiers médicaux et des séquences génomiques, le cursus inclut "
                    "un enseignement obligatoire sur le RGPD appliqué aux données de santé, l'anonymisation, la pseudonymisation "
                    "et la traçabilité des expériences cliniques.",
                    "Les diplômés rejoignent des instituts de recherche biomédicale, des hôpitaux universitaires ou des "
                    "entreprises de biotechnologie comme ingénieurs bio-informaticiens ou biostatisticiens."
                ],
            ),
        ],
    },
]


# ---------------------------------------------------------------------------
# Markdown documents
# ---------------------------------------------------------------------------

MD_DOCUMENTS: List[Dict[str, object]] = [
    {
        "filename": "data_engineering_handbook_en.md",
        "title": "Modern Data Engineering Patterns (Original Technical Note)",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "en",
        "content": """# Modern Data Engineering Patterns

*Note: Original educational reference written for the Semantic Document Search Engine demo corpus.*

## ETL vs ELT and the Lakehouse Architecture

Data pipelines move raw operational data into analytical platforms suitable for reporting and machine learning.
Traditional **ETL** (Extract, Transform, Load) transforms records before loading them into a rigid relational warehouse.
Modern **ELT** reverses the last two steps, storing raw immutable snapshots inside low-cost object storage and running
versioned SQL or Python transformations inside the compute engine.

The lakehouse pattern combines cheap columnar formats such as **Apache Parquet** with transactional table layers
(ACID guarantees, schema evolution, and time travel), eliminating brittle duplication between data lakes and warehouses.

## Event Streaming and Storage Optimization

Real-time ingestion platforms such as **Apache Kafka** decouple producers from downstream consumers through partitioned,
append-only commit logs. Partition keys must be chosen carefully to preserve ordering while avoiding hot shards.

For relational workloads, **PostgreSQL** remains a versatile workhorse. Proper B-tree, GIN, and HNSW vector indexing
can lower query latency by orders of magnitude. Analytical queries benefit from partitioning by date, compression,
and predicate pushdown over Parquet row groups.

## Data Quality and Governance

Automated validation checks should enforce schema contracts, null-rate thresholds, uniqueness constraints, and
freshness SLAs before publishing curated tables. Lineage tracking connects dashboard metrics and ML training datasets
back to their originating source tables, simplifying incident debugging and regulatory audits.
""",
    },
    {
        "filename": "ethique_ia_rgpd_note_fr.md",
        "title": "Gouvernance de l'IA, Protection de la Vie Privée et Réglementation Européenne",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "fr",
        "content": """# Gouvernance de l'IA, Protection de la Vie Privée et Réglementation Européenne

*Note pédagogique originale rédigée pour le corpus de démonstration Semantic Document Search Engine.*

## Le RGPD et la Minimisation des Données

Le **Règlement Général sur la Protection des Données (RGPD)** encadre la collecte, le stockage et le traitement des
données personnelles au sein de l'Union européenne. Il impose plusieurs principes structurants pour tout projet de
Data Science : licéité et transparence du traitement, limitation des finalités, **minimisation des données**, exactitude,
conservation limitée et sécurité appropriée.

Lors de l'indexation de documents internes dans un moteur de recherche sémantique, il convient d'exclure les fichiers
confidentiels ou non autorisés, de ne jamais envoyer de données personnelles vers des API externes sans base légale,
et de prévoir la suppression effective d'un document et de ses vecteurs associés (droit à l'effacement).

## L'AI Act et la Classification par Niveau de Risque

Le règlement européen sur l'intelligence artificielle (**AI Act**) adopte une approche proportionnée fondée sur les
risques : pratiques interdites, systèmes à haut risque (recrutement, santé, crédit, infrastructures critiques), systèmes
à risque limité soumis à des obligations de transparence, et systèmes à risque minimal.

Pour les systèmes à haut risque, les développeurs doivent fournir une documentation technique exhaustive, un contrôle
humain effectif, des tests de robustesse et une évaluation rigoureuse des biais algorithmiques sur des sous-groupes
démographiques pertinents.

## Explicabilité et Audits de Performance

L'explicabilité vise à permettre aux utilisateurs finaux de comprendre pourquoi une décision ou un classement a été
produit. Dans un moteur de recherche documentaire, afficher le passage source exact, le numéro de page et la nature
du score (BM25 lexical vs similarité cosinus sémantique) renforce la vérifiabilité et limite les risques de confiance excessive.
""",
    },
]


# ---------------------------------------------------------------------------
# Plain text documents
# ---------------------------------------------------------------------------

TXT_DOCUMENTS: List[Dict[str, object]] = [
    {
        "filename": "faq_admissions_international_en.txt",
        "title": "Fictional International Graduate Admissions FAQ",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "en",
        "content": """FICTIONAL INTERNATIONAL GRADUATE ADMISSIONS FAQ
(Original demo document created for Semantic Document Search Engine.)

Q1: What are the typical application deadlines for the autumn semester?
Priority review for scholarships closes on February 15. General international applications remain open until April 30,
while EU candidates may submit files until June 15. Incomplete dossiers missing transcripts or language certificates
are deferred to the next cycle.

Q2: What language certificates are accepted for English-taught programs?
Applicants whose previous degree was not taught in English must submit IELTS Academic (minimum overall score 6.5),
TOEFL iBT (minimum 88), or Cambridge C1 Advanced. French-taught tracks generally ask for DELF B2 or DALF C1.

Q3: How long does the student visa process take after receiving an acceptance letter?
Consular processing times vary significantly by country, typically between four and twelve weeks. Admitted students
should schedule embassy appointments immediately after paying any required seat deposit and preparing proof of financial
resources and health insurance.

Q4: What makes a strong technical portfolio for Master's programs in AI or Data Science?
Admissions committees value well-documented GitHub repositories featuring reproducible experiments, automated unit tests,
clear problem statements, honest discussion of limitations, and concise README instructions rather than copied notebook tutorials.

Q5: Are housing options available on campus?
A limited number of subsidized studio apartments are reserved for first-year international students who confirm admission
before May 1. Others receive guidance for verified private residences and roommate platforms near campus transit lines.
""",
    },
    {
        "filename": "guide_bourses_mobilite_fr.txt",
        "title": "Guide Fictif des Bourses, Financements et Mobilité Étudiante",
        "author": "Semantic Document Search Engine Demo Corpus",
        "language": "fr",
        "content": """GUIDE FICTIF DES BOURSES, FINANCEMENTS ET MOBILITE ETUDIANTE
(Document de démonstration original créé pour Semantic Document Search Engine.)

1. Bourses d'excellence académique
Plusieurs bourses au mérite couvrent tout ou partie des frais d'inscription ainsi qu'une allocation mensuelle comprise
entre 600 EUR et 1 100 EUR. Les critères d'attribution prennent en compte la moyenne générale, la progression académique,
les recommandations pédagogiques et la qualité des projets techniques ou scientifiques réalisés.

2. Programme de mobilité européenne Erasmus+
Les étudiants inscrits en première année de Master peuvent effectuer un semestre d'échange académique ou un stage de
recherche dans une université partenaire européenne via le programme Erasmus+. La bourse mensuelle varie selon le coût
de la vie du pays d'accueil. Le dossier de mobilité doit être déposé au moins cinq mois avant le départ.

3. Contrats d'alternance et apprentissage
Dans certains parcours (notamment architecture cloud, DevOps et ingénierie logicielle), la formation peut être suivie
en alternance. L'entreprise d'accueil prend en charge les frais de scolarité et verse une rémunération mensuelle selon
l'âge et l'année d'études de l'apprenti.

4. Logement étudiant et démarches d'installation
Il est recommandé de constituer un dossier locatif complet dès l'admission : lettre d'acceptation, justificatif de
ressources ou attestation de bourse, pièce d'identité et garant financier. Des résidences universitaires proposent
des chambres meublées à loyer modéré à proximité des lignes de transport.
""",
    },
]


def _build_pdf(doc_spec: Dict[str, object], out_path: Path) -> None:
    """Create a realistic multi-page PDF with running headers and footers."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    title = str(doc_spec["title"])
    author = str(doc_spec["author"])
    subject = str(doc_spec["subject"])
    pages = doc_spec["pages"]
    running_header = f"DEMO CORPUS - {title[:72]}"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=17,
        spaceAfter=10,
        leading=22,
    )
    subtitle_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor="#4b5563",
        spaceAfter=16,
    )
    heading_style = ParagraphStyle(
        "SecHeading",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=8,
        spaceAfter=8,
        leading=17,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=15.5,
        spaceAfter=10,
    )

    def _draw_chrome(canvas, doc):
        canvas.saveState()
        width, height = A4
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor("#6b7280")
        canvas.drawString(2 * cm, height - 1.2 * cm, running_header)
        canvas.line(2 * cm, height - 1.35 * cm, width - 2 * cm, height - 1.35 * cm)
        canvas.drawCentredString(width / 2.0, 1.1 * cm, f"Page {doc.page} / {len(pages)}")
        canvas.restoreState()

    story = []
    for idx, (sec_heading, paragraphs) in enumerate(pages):
        if idx == 0:
            story.append(Paragraph(title, title_style))
            story.append(
                Paragraph(
                    "Original synthetic demo document created for Semantic Document Search Engine (MIT License). "
                    "Not a real university publication.",
                    subtitle_style,
                )
            )
        story.append(Paragraph(sec_heading, heading_style))
        for p_text in paragraphs:
            story.append(Paragraph(p_text, body_style))
        story.append(Spacer(1, 0.3 * cm))
        if idx < len(pages) - 1:
            story.append(PageBreak())

    pdf = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2.2 * cm,
        bottomMargin=2 * cm,
        title=title,
        author=author,
        subject=subject,
    )
    pdf.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)


def _build_docx(doc_spec: Dict[str, object], out_path: Path) -> None:
    """Create a multi-section DOCX document with explicit page breaks."""
    from docx import Document

    doc = Document()
    doc.core_properties.title = str(doc_spec["title"])
    doc.core_properties.author = str(doc_spec["author"])
    doc.core_properties.subject = "Original demo document (MIT License)"

    doc.add_heading(str(doc_spec["title"]), level=0)
    note = doc.add_paragraph(
        "Original fictional demo document created for Semantic Document Search Engine (MIT License)."
    )
    note.runs[0].italic = True

    pages = doc_spec["pages"]
    for idx, (sec_heading, paragraphs) in enumerate(pages):
        doc.add_heading(sec_heading, level=1)
        for p_text in paragraphs:
            doc.add_paragraph(p_text)
        if idx < len(pages) - 1:
            doc.add_page_break()

    doc.save(str(out_path))


def _build_scanned_pdf_fixture(out_path: Path) -> None:
    """Create a tiny image-only PDF with zero extractable text for OCR-detection tests."""
    import struct
    import zlib

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    # Minimal valid 20x20 RGB PNG built purely with stdlib (no PIL hard requirement)
    width, height = 20, 20
    raw = b"".join(b"\x00" + (b"\xd0\xd0\xd0" * width) for _ in range(height))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )

    import io

    c = canvas.Canvas(str(out_path), pagesize=A4)
    img = ImageReader(io.BytesIO(png_bytes))
    c.drawImage(img, 100, 400, width=300, height=200)
    c.showPage()
    c.save()


def build_all() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    provenance_entries: List[Dict[str, str]] = []

    for spec in PDF_DOCUMENTS:
        out = DEMO_DIR / str(spec["filename"])
        _build_pdf(spec, out)
        provenance_entries.append(
            {
                "filename": str(spec["filename"]),
                "title": str(spec["title"]),
                "format": "pdf",
                "language": str(spec["language"]),
                "origin_url": "N/A (locally generated original demo document)",
                "author": PROJECT_ORIGIN,
                "license": PROJECT_LICENSE,
                "retrieved_at": GENERATED_DATE,
                "is_synthetic_demo": "true",
            }
        )

    for spec in DOCX_DOCUMENTS:
        out = DEMO_DIR / str(spec["filename"])
        _build_docx(spec, out)
        provenance_entries.append(
            {
                "filename": str(spec["filename"]),
                "title": str(spec["title"]),
                "format": "docx",
                "language": str(spec["language"]),
                "origin_url": "N/A (locally generated original demo document)",
                "author": PROJECT_ORIGIN,
                "license": PROJECT_LICENSE,
                "retrieved_at": GENERATED_DATE,
                "is_synthetic_demo": "true",
            }
        )

    for spec in MD_DOCUMENTS:
        out = DEMO_DIR / str(spec["filename"])
        out.write_text(str(spec["content"]).strip() + "\n", encoding="utf-8")
        provenance_entries.append(
            {
                "filename": str(spec["filename"]),
                "title": str(spec["title"]),
                "format": "md",
                "language": str(spec["language"]),
                "origin_url": "N/A (locally generated original demo document)",
                "author": PROJECT_ORIGIN,
                "license": PROJECT_LICENSE,
                "retrieved_at": GENERATED_DATE,
                "is_synthetic_demo": "true",
            }
        )

    for spec in TXT_DOCUMENTS:
        out = DEMO_DIR / str(spec["filename"])
        out.write_text(str(spec["content"]).strip() + "\n", encoding="utf-8")
        provenance_entries.append(
            {
                "filename": str(spec["filename"]),
                "title": str(spec["title"]),
                "format": "txt",
                "language": str(spec["language"]),
                "origin_url": "N/A (locally generated original demo document)",
                "author": PROJECT_ORIGIN,
                "license": PROJECT_LICENSE,
                "retrieved_at": GENERATED_DATE,
                "is_synthetic_demo": "true",
            }
        )

    prov_payload = {
        "corpus_name": "Semantic Document Search Engine - Original Bilingual Demo Corpus",
        "license": PROJECT_LICENSE,
        "generated_at": GENERATED_DATE,
        "notice": (
            "All files in data/demo/ are original synthetic/educational documents created specifically "
            "for demonstrating multilingual retrieval. They must never be cited as real scientific papers "
            "or official university handbooks."
        ),
        "documents": provenance_entries,
    }
    (DEMO_DIR / "provenance.json").write_text(
        json.dumps(prov_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Generate test fixtures for edge-case validation
    _build_scanned_pdf_fixture(FIXTURES_DIR / "scanned_image_only.pdf")
    (FIXTURES_DIR / "empty_file.txt").write_text("   \n\n\t  ", encoding="utf-8")
    print(f"Generated {len(provenance_entries)} demo documents in {DEMO_DIR}")
    print(f"Generated edge-case test fixtures in {FIXTURES_DIR}")


if __name__ == "__main__":
    build_all()
