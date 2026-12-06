# Qwen4-35B-A3B — Benchmarks locaux

**Évaluation cognitive, décodage spéculatif MTP, vision et contexte long sur une RTX 3090.**

Campagne interne du 4 au 6 décembre 2026, réalisée pour le développement d'[Agentic RAG](https://github.com/Fighter777/agentic-rag).

| Profil retenu | Exactitude sémantique à 16K | Débit sur le corpus | Contexte maximal validé |
|---|---:|---:|---:|
| UD-IQ4_XS · Low · MTP | 102/102 | 122,81 t/s | 196 608 tokens |

Ces mesures proviennent de recettes distinctes : le profil 128K obtient 101/102 sur le corpus cognitif ; le palier 192K est validé sur un test de récupération à contexte long, non sur l'intégralité du corpus.

## 1. Plateforme et méthode

| Composant | Configuration |
|---|---|
| GPU | NVIDIA RTX 3090, 24 Gio |
| RAM | 64 Gio |
| Système | Windows |
| Moteur Qwen4 | llama.cpp b12992-a274a3948 |
| Modèle | Qwen4-35B-A3B GGUF |
| Quantification des poids | UD-IQ4_XS et UD-Q4_K_M |
| Chargement | 42/42 couches GPU ; Engram en RAM |
| Embeddings | Multilingual E5 Base, 768 dimensions |
| MTP | Tête intégrée, draft-mtp, profondeur maximale 2 |

Les tests cognitifs comparent les mêmes 102 questions sans RAG ni outil, température 0, seed 42, top_p=1, top_k=0, min_p=0. En Low, le budget total est de 2 048 tokens, dont un budget de raisonnement demandé de 1 600. Ce dernier n'est pas confirmé indépendamment par les compteurs du moteur. La VRAM globale inclut les autres usages graphiques.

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

## 2. Débit initial et coexistence avec E5

Le premier essai Qwen4 à 16K, raisonnement Off, utilise un prompt de 51 tokens et une génération de 256 tokens, trois fois par profil, E5 résident.

| Mesure médiane | Sans MTP | Avec MTP |
|---|---:|---:|
| Génération | 110,04 t/s | 132,48 t/s |
| Traitement du prompt | 408,51 t/s | 378,64 t/s |
| Premier contenu, hors file | 129 ms | 160 ms |
| Pic VRAM | 22 278 Mio | 23 079 Mio |

Gain de génération : **20,4 %**. Acceptation MTP : 142/223, soit 63,7 %.

Les appels d'outils, le JSON Schema, l'annulation en streaming et la libération du slot ont été vérifiés via le routeur applicatif. Une requête E5 CUDA a fourni 768 dimensions pendant une génération Qwen4.

Un essai à 32K sans MTP a traité 29 540 tokens synthétiques et retrouvé un repère initial. Deux slots de 16K sans MTP ont atteint 82,17 et 88,42 t/s par requête ; le débit agrégé mesuré de bout en bout est de 111,45 t/s, et non la somme des débits instantanés.

## 3. Exactitude cognitive et choix de quantification

Le corpus comprend arithmétique, Python, calcul informatique, logique, algorithmes et extraits multilangages, dont 19 cas relatifs à range(). Des références exécutées contrôlent 31 extraits. Les scores officiels prennent en compte les règles du banc ; les scores sémantiques évaluent le contenu attendu indépendamment de certains écarts de représentation.

| Profil à 16K | Score officiel | Score sémantique | Format strict |
|---|---:|---:|---:|
| Qwen3.8 Off | 86/102 | 86/102 | 102/102 |
| Qwen4 IQ4_XS Off | 77/102 | 89/102 | 88/102 |
| Qwen4 Q4_K_M Off | 82/102 | 91/102 | 93/102 |
| Qwen4 IQ4_XS Low | 98/102 | 99/102 | 102/102 |
| Qwen4 Q4_K_M Low | 100/102 | 100/102 | 101/102 |
| **Qwen4 IQ4_XS Low + MTP** | **101/102** | **102/102** | **102/102** |

```mermaid
xychart-beta
    title "Exactitude officielle — 102 questions"
    x-axis ["3.8 Off", "XS Off", "KM Off", "XS Low", "KM Low", "XS Low MTP"]
    y-axis "Réponses conformes" 0 --> 102
    bar [86,77,82,98,100,101]
```

En mode Off, le modèle a notamment répondu 55 au calcul Python sum(x*x for x in range(1,5)), dont le résultat est 30. La décomposition du problème et le raisonnement Low ont corrigé ce cas sur IQ4_XS. Le changement de quantification corrige certaines erreurs mais en introduit d'autres.

### Coût mémoire de la quantification des poids

Mesures appariées sans MTP, E5 arrêté, contexte 16K :

| Mesure | IQ4_XS | Q4_K_M |
|---|---:|---:|
| Poids GPU | 18 655,56 Mio | 21 657,78 Mio |
| Pic VRAM globale | 20 787 Mio | 23 636 Mio |
| VRAM libre minimale | 3 536 Mio | 687 Mio |
| Génération soutenue | 105,09 t/s | 101,77 t/s |

Q4_K_M consomme 2 849 Mio de VRAM globale supplémentaires. En Low sans MTP, son gain cognitif est limité à deux réponses officielles et une réponse sémantique sur 102. Le compromis retenu est donc **IQ4_XS Low + MTP**, sans prétendre qu'il domine universellement Q4_K_M.

## 4. Low et décodage spéculatif MTP

Même corpus, même quantification IQ4_XS, contexte 16K, E5 arrêté.

| Mesure | Low | Low + MTP |
|---|---:|---:|
| Score officiel | 98/102 | 101/102 |
| Score sémantique | 99/102 | 102/102 |
| Latence médiane | 431 ms | 424 ms |
| Temps total | 49,81 s | 46,68 s |
| Génération | 102,89 t/s | 122,81 t/s |
| Acceptation MTP | — | 68,57 % |

### Trois tâches de développement plus longues

| Tâche | Low | Low + MTP | Durée sans / avec MTP |
|---|---:|---:|---:|
| Fenêtre et déduplication | 107,67 t/s | 139,51 t/s | 11,97 / 14,33 s |
| Recherche dichotomique | 107,57 t/s | 139,19 t/s | 16,83 / 13,42 s |
| Correction de fusion stable | 107,60 t/s | 138,74 t/s | 17,44 / 13,30 s |

```mermaid
xychart-beta
    title "Génération sans et avec MTP"
    x-axis ["Off court", "Low cognitif", "Dev 1", "Dev 2", "Dev 3"]
    y-axis "Tokens/s" 0 --> 150
    bar [110.04,102.89,107.67,107.57,107.60]
    bar [132.48,122.81,139.51,139.19,138.74]
```

Première série : sans MTP ; deuxième série : avec MTP.

Le temps cumulé des trois tâches baisse de 46,24 à 41,05 secondes, malgré davantage de tokens générés. L'acceptation MTP atteint 70,26 %. Les contrôles de contenu passent dans les deux profils, mais certaines explications restent erronées. Les extraits ont été contrôlés syntaxiquement, pas entièrement validés par exécution. Le JSON brut n'est pas systématique. Chaque paire de tâches longues n'a été exécutée qu'une fois.

Le pic VRAM textuel avec Low + MTP atteint environ 21 580 Mio sans E5. La référence historique à environ 37 t/s pour Qwen3.8 correspond à d'autres charges et n'est pas directement comparable.

## 5. Vision et multimodalité

Corpus de 22 cas sur 20 images : OCR, code, interface, électronique, graphiques, comptage, relations spatiales et informations absentes ; deux cas multi-images.

| Profil | Score officiel | Score sémantique |
|---|---:|---:|
| Qwen3.8 Off | 6/22 | 18/22 |
| Qwen4 IQ4_XS Off | 1/22 | 18/22 |
| Qwen4 IQ4_XS Low | 17/22 | 19/22 |
| Qwen4 IQ4_XS Low + MTP | 18/22 | 19/22 |

```mermaid
xychart-beta
    title "Vision — scores sur 22"
    x-axis ["3.8 Off","4 Off","4 Low","4 Low MTP"]
    y-axis "Cas réussis" 0 --> 22
    bar [6,1,17,18]
    bar [18,18,19,19]
```

Première série : score officiel ; deuxième série : score sémantique.

Vision, Low et MTP fonctionnent simultanément via l'API llama.cpp, y compris avec deux images dans une requête. Le pic VRAM atteint 22 943 Mio, E5 arrêté. MTP augmente le débit médian de génération de 31,5 % et réduit la durée médiane des réponses d'environ 20 %, avec des corrections et des régressions ponctuelles.

L'intégration de image_url au routeur Agentic RAG reste à réaliser. Cette recette valide le moteur d'inférence, non la chaîne multimodale applicative complète.

## 6. Contexte natif et capacité effectivement exploitable

Les métadonnées du modèle déclarent n_ctx_train = 1 048 576. Cette limite native n'est pas équivalente à une capacité matériellement validée.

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

### Protocole de contexte long

Low + MTP, un slot, E5 et projecteur arrêtés. Remplissage à environ 90 % avec un dossier technique synthétique varié. Cinq valeurs uniques sont réparties à 1 %, 25 %, 50 %, 75 % et 98 % ; une sixième valeur absente doit produire null. Comptage exact du prompt rendu, vérification de l'absence de troncature. Un essai long achevé par palier.

| Slot / cache GPU | Tokens injectés | Prefill | Débit en charge | Récupération | VRAM libre min. |
|---|---:|---:|---:|---:|---:|
| 32 768 FP16 | 29 457 | 10,12 s | 128,51 t/s | 6/6 | 1 670 Mio |
| 65 536 Q8_0 | 58 983 | 20,74 s | 98,16 t/s | 6/6 | 1 237 Mio |
| **131 072 Q4_0** | **117 975** | **56,41 s** | **84,62 t/s** | **6/6** | **1 085 Mio**¹ |
| 196 608 Q4_0 | 176 996 | 115,28 s | 70,42 t/s | 6/6 | 594 Mio |

¹ Minimum sur les deux sessions du profil 128K ; 1 100 Mio durant le test long seul.

```mermaid
xychart-beta
    title "Débit de génération à 90 % de remplissage"
    x-axis ["32K FP16","64K Q8","128K Q4","192K Q4"]
    y-axis "Tokens/s" 0 --> 140
    bar [128.51,98.16,84.62,70.42]
```

```mermaid
xychart-beta
    title "Temps de traitement du prompt"
    x-axis ["32K","64K","128K","192K"]
    y-axis "Secondes" 0 --> 120
    line [10.12,20.74,56.41,115.28]
```

### Allocation mémoire des quatre caches (Mio)

| Slot / cache | KV principal | QSA principal | KV MTP | QSA MTP | Total |
|---|---:|---:|---:|---:|---:|
| 32K FP16 | 640 | 160 | 64 | 16 | 880 |
| 64K Q8_0 | 680 | 170 | 68 | 17 | 935 |
| 128K Q4_0 | 720 | 180 | 72 | 18 | 990 |
| 192K Q4_0 | 1 080 | 270 | 108 | 27 | 1 485 |

```mermaid
xychart-beta
    title "Pic VRAM globale"
    x-axis ["32K","64K","128K","192K"]
    y-axis "Mio" 0 --> 24576
    bar [22653,23086,23223,23729]
```

Le passage de 32K FP16 à 128K Q4_0 ne coûte que 110 Mio supplémentaires pour les quatre caches, mais les buffers de calcul croissent avec le contexte. Le coût du prefill augmente nettement.

À 256K, le placement en RAM a permis de démarrer le slot, mais la génération sur un prompt court chute à 10,31 t/s contre 97,50 t/s avec caches GPU à 128K. Le graphe de calcul passe de deux à 286 découpages. Le test long a été interrompu ; 256K, 512K et 1M ne sont pas validés. La limite mesurée est donc **192K**, avec une marge de sécurité insuffisante pour un usage quotidien.

### Contrôle cognitif du cache Q4_0

| Mesure | 16K FP16 | 128K Q4_0 |
|---|---:|---:|
| Score officiel | 101/102 | 100/102 |
| Score sémantique | 102/102 | 101/102 |
| Format strict | 102/102 | 102/102 |
| Génération | 122,81 t/s | 122,52 t/s |
| Latence médiane | 424 ms | 387 ms |
| Acceptation MTP | 68,57 % | 69,85 % |

Une régression apparaît sur les 102 cas. La capacité du slot et le microlot ayant aussi changé, l'écart n'est pas attribuable exclusivement au cache. Ces questions courtes ne mesurent pas la qualité du raisonnement sur un contexte entièrement rempli.

### Paramètres de reproduction (extrait générique)

Les paramètres suivants résument le profil 128K testé ; ils doivent être adaptés à l'installation locale et à la version du moteur. Aucun chemin ou endpoint réel n'est publié.

```text
llama-server --model MODEL.gguf --ctx-size 131072 --parallel 1
  --gpu-layers all --fit off --load-mode none --lazy-mode off
  --override-tensor per_layer_token_embd=CPU
  --jinja --reasoning auto --flash-attn on
  --spec-type draft-mtp --spec-draft-n-max 2
  --cache-type-k q4_0 --cache-type-v q4_0
  --spec-draft-type-k q4_0 --spec-draft-type-v q4_0
  --ubatch-size 256 --no-kv-unified
  --no-cache-prompt --cache-ram 0 --no-context-shift
```

Le raisonnement Low est demandé au niveau de la requête. L'extrait présente les arguments, non une commande directement exécutable sur tous les shells.

## 7. Profils retenus pour Agentic RAG

| Profil | Contexte | Cache | Statut |
|---|---:|---|---|
| Standard | 16 384 | FP16 | Validé avec E5 lors du J5 |
| Intermédiaire | 32 768 | FP16 | Validé seul |
| Étendu | 65 536 | Q8_0 | Validé seul |
| Grand contexte | 131 072 | Q4_0 | Validé seul, microlot 256 |
| Expérimental | 196 608 | Q4_0 | Validé seul, microlot 128 |

La recette J5 confirme la coexistence Qwen4 + E5 à 16K, avec un pic global de 23 303 Mio. La coexistence à 128K, la vision à contexte long et l'exécution parallèle avec Low + MTP restent à valider.

## 8. Limites et sources

Les mesures proviennent des rapports internes QWEN4_RESULTATS, QWEN4_COGNITIVE_RESULTATS, QWEN4_QUANTIFICATION_RESULTATS, QWEN4_LOW_MTP_RESULTATS et QWEN4_LONG_CONTEXT_RESULTATS, ainsi que du compte rendu de recette vision. Les corpus et traces brutes ne sont pas inclus dans cette publication. Les scores ne doivent pas être extrapolés à tous les usages ; les tests fonctionnels des agents et du code produit restent nécessaires.

Références techniques utilisées dans les rapports :

- [Fiche du modèle Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [llama.cpp — version b12992](https://github.com/ggml-org/llama.cpp/releases/tag/b12992)

Les chemins absolus, adresses réseau, noms de machines, identifiants locaux et secrets sont exclus. Seuls les paramètres techniques utiles et les résultats agrégés sont publiés.
