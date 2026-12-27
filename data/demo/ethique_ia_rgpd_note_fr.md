# Gouvernance de l'IA, Protection de la Vie Privée et Réglementation Européenne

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
