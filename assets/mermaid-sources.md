# Sources des schémas

Définitions Mermaid d'origine, conservées pour référence.

## protocole.svg

```mermaid
flowchart TD
    A["Corpus et réponses attendues"] --> B["Banc de test / API"]
    B --> C["llama.cpp · Qwen4"]
    C --> D["GPU · poids, caches KV, QSA, MTP"]
    C --> E["RAM · Engram"]
    C --> F["Réponses et timings"]
    F --> G["Correcteurs déterministes"]
    D --> H["Télémétrie mémoire"]
    E --> H
    G --> I["Comparaison appariée des profils"]
    H --> I
    classDef model fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef mem fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef result fill:#f3e8ff,stroke:#9333ea,color:#581c87
    class B,C model
    class D,E,H mem
    class G,I result
```

## exactitude-cognitive.svg

```mermaid
xychart-beta
    title "Exactitude officielle — 102 questions"
    x-axis ["3.8 Off", "XS Off", "KM Off", "XS Low", "KM Low", "XS Low MTP"]
    y-axis "Réponses conformes" 0 --> 102
    bar [86,77,82,98,100,101]
```

## debit-mtp.svg

```mermaid
xychart-beta
    title "Génération sans et avec MTP"
    x-axis ["Off court", "Low cognitif", "Dev 1", "Dev 2", "Dev 3"]
    y-axis "Tokens/s" 0 --> 150
    bar [110.04,102.89,107.67,107.57,107.60]
    bar [132.48,122.81,139.51,139.19,138.74]
```

## vision.svg

```mermaid
xychart-beta
    title "Vision — scores sur 22"
    x-axis ["3.8 Off","4 Off","4 Low","4 Low MTP"]
    y-axis "Cas réussis" 0 --> 22
    bar [6,1,17,18]
    bar [18,18,19,19]
```

## architecture-caches.svg

```mermaid
flowchart TD
    T["Architecture hybride du modèle"] --> D["Gated DeltaNet"]
    T --> Q["Qwen Sparse Attention"]
    D --> R["État récurrent"]
    Q --> K["Cache KV principal"]
    Q --> I["Cache indexeur QSA"]
    M["Tête MTP intégrée"] --> MK["Cache KV MTP"]
    M --> MI["Cache QSA MTP"]
    K --> P["Quantification des caches"]
    I --> P
    MK --> P
    MI --> P
    P --> G["Placement GPU prioritaire"]
    P -.-> H["Placement RAM · débit dégradé"]
    classDef recur fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef attn fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef mtp fill:#f3e8ff,stroke:#9333ea,color:#581c87
    class D,R recur
    class Q,K,I attn
    class M,MK,MI mtp
```

## contexte-long-debit.svg

```mermaid
xychart-beta
    title "Débit de génération à 90 % de remplissage"
    x-axis ["32K FP16","64K Q8","128K Q4","192K Q4"]
    y-axis "Tokens/s" 0 --> 140
    bar [128.51,98.16,84.62,70.42]
```

## contexte-long-prefill.svg

```mermaid
xychart-beta
    title "Temps de traitement du prompt"
    x-axis ["32K","64K","128K","192K"]
    y-axis "Secondes" 0 --> 120
    line [10.12,20.74,56.41,115.28]
```

## contexte-long-vram.svg

```mermaid
xychart-beta
    title "Pic VRAM globale"
    x-axis ["32K","64K","128K","192K"]
    y-axis "Mio" 0 --> 24576
    bar [22653,23086,23223,23729]
```
