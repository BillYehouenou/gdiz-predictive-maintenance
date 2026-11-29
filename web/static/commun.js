// Commun aux trois pages : accès à l'API, formats, libellés et couleurs, export PDF.

async function appel(chemin, options) {
  const reponse = await fetch(`/api/v1${chemin}`, options);
  if (!reponse.ok) throw new Error(`${(await reponse.json().catch(() => ({}))).detail ?? reponse.status}`);
  return reponse.json();
}
export const lire = (chemin) => appel(chemin);
export const envoyer = (chemin, corps) =>
  appel(chemin, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(corps) });

// Échappe tout texte venu des données avant de l'insérer dans le HTML
export const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// Séparateur de milliers : espace insécable normale, l'espace fine du format français étant à peine visible en Inter
const fr = (d) => {
  const format = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: d, minimumFractionDigits: d });
  return { format: (v) => format.format(v).replace(/\u202f/g, "\u00a0") };
};
export const nombre = (v, d = 0) => (v == null ? "—" : fr(d).format(v));
export const pourcent = (v, d = 1) => (v == null ? "—" : `${fr(d).format(v * 100)} %`);
export const millions = (v, d = 1) => `${fr(d).format(v / 1e6)} M`;
export const montant = (v) => (v === 0 ? "0" : Math.abs(v) >= 1e6 ? millions(v) : `${fr(0).format(v / 1e3)} k`); // FCFA lisibles
// « Sam. 3 » et « 08:00 » : jour court et heure d'un créneau
export const jourCourt = (iso) => {
  const j = new Date(iso).toLocaleDateString("fr-FR", { weekday: "short", day: "numeric" });
  return j.charAt(0).toUpperCase() + j.slice(1);
};
export const heure = (iso) => new Date(iso).toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });
export const dateLongue = (iso) => new Date(iso).toLocaleDateString("fr-FR", { weekday: "short", day: "numeric", month: "short" });

export const LIBELLES_STATUT = { normal: "Normal", surveillance: "Surveillance", panne_predite: "Panne prédite", en_panne: "En panne" };
// Couleurs des causes : thème Subframe (une couleur par cause, distincte de celles des statuts)
export const CAUSES = {
  TWF: { libelle: "Usure", couleur: "var(--cause-usure)" },
  HDF: { libelle: "Surchauffe", couleur: "var(--cause-surchauffe)" },
  OSF: { libelle: "Surcharge méca.", couleur: "var(--cause-surcharge)" },
  PWF: { libelle: "Électrique", couleur: "var(--cause-electrique)" },
  RNF: { libelle: "Aléatoire", couleur: "var(--cause-aleatoire)" },
};
// Familles de features du modèle, dans la couleur de la cause qu'elles annoncent
export const FAMILLES = {
  "Usure et entretien": "var(--cause-usure)",
  Surchauffe: "var(--cause-surchauffe)",
  "Surcharge mécanique": "var(--cause-surcharge)",
  "Environnement / réseau": "var(--cause-electrique)",
};
export const RESULTATS = {
  defaut_confirme: { libelle: "Défaut confirmé", detail: "Panne évitée" },
  degradation: { libelle: "Dégradation", detail: "Utile, mais en avance" },
  rien: { libelle: "Rien d'anormal", detail: "Fausse alerte" },
};

export const squelette = (h = 120) => `<div class="squelette" style="--h: ${h}px" aria-label="Chargement"></div>`;

// Affiche l'erreur dans le conteneur, avec un bouton qui relance le chargement
export function erreur(conteneur, e, relancer) {
  conteneur.innerHTML = `<div class="erreur" role="alert"><span>Chargement impossible : ${esc(e.message)}</span>
    <button type="button" class="btn">Réessayer</button></div>`;
  conteneur.querySelector("button").addEventListener("click", relancer);
}

// L'impression du navigateur produit le PDF ; le nom du fichier vient du titre de la page
document.querySelectorAll("[data-export]").forEach((b) =>
  b.addEventListener("click", () => {
    const { title } = document;
    document.title = `Rapport GDIZ ${b.dataset.export} ${new Date().toISOString().slice(0, 10)}`;
    window.print();
    document.title = title;
  }),
);
