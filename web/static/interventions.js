import { CAUSES, RESULTATS, dateLongue, envoyer, erreur, esc, heure, lire, nombre, squelette } from "./commun.js";

const $ = (id) => document.getElementById(id);
const FILTRES = { tous: "Tous", planifie: "Planifiés", cloture: "Clôturés" };
let ordres = [], filtre = "tous", technicien = "", choisi = Number(new URLSearchParams(window.location.search).get("ot")) || null;

const quand = (iso) => `${dateLongue(iso)} · ${heure(iso)}`;
const pastille = (o) => (o.statut === "planifie" ? '<span class="pastille bleue">Planifié</span>'
  : `<span class="pastille ${o.resultat === "rien" ? "grise" : "verte"}">${esc(RESULTATS[o.resultat].detail)}</span>`);

function afficherListe() {
  const texte = $("recherche").value.trim().toLowerCase();
  const visibles = ordres.filter((o) => (filtre === "tous" || o.statut === filtre) && (!technicien || o.technicien === technicien)
    && (!texte || `ot-${o.id} m${o.numero} ${o.nom} ${o.cause_predite ?? ""}`.toLowerCase().includes(texte)));
  $("nb-ordres").textContent = nombre(ordres.length);
  $("filtres").innerHTML = Object.entries(FILTRES).map(([cle, libelle]) => {
    const n = cle === "tous" ? ordres.length : ordres.filter((o) => o.statut === cle).length;
    return `<button type="button" data-filtre="${cle}" aria-pressed="${cle === filtre}">${libelle} ${n}</button>`;
  }).join("");
  $("ordres").innerHTML = visibles.length
    ? visibles.map((o) => `<li><button type="button" data-ot="${o.id}" aria-current="${o.id === choisi}">
        <span class="tuile">M${esc(o.numero)}</span>
        <span class="ot-texte"><b>OT-${o.id} · ${esc(o.cause_predite ?? "Contrôle")}</b><span class="discret">${esc(quand(o.creneau))} · ${esc(o.technicien_nom)}</span></span>
        ${pastille(o)}</button></li>`).join("")
    : `<li class="vide">${ordres.length ? "Aucun ordre pour ce filtre." : 'Aucun ordre de travail. Planifiez-en un depuis la <a href="/machines">fiche d\'une machine</a>.'}</li>`;
}

// Étapes de l'ordre : alerte (date des données à la création), planifiée (créneau), clôture
function etapes(o) {
  const faite = o.statut === "cloture";
  return `<ol class="etapes">
    <li class="faite"><b>Alerte</b><span>${esc(quand(o.cree_le))}</span></li>
    <li class="faite"><b>Planifiée</b><span>${esc(quand(o.creneau))} · ${esc(o.technicien_nom)}</span></li>
    <li class="${faite ? "faite" : "en-cours"}"><b>Clôture</b><span>${faite ? esc(RESULTATS[o.resultat].libelle) : "Compte rendu à saisir"}</span></li>
  </ol>`;
}

function formulaire(o) {
  return `<form id="cloture">
    <h3>Compte rendu de l'intervention</h3>
    <fieldset class="resultats"><legend>Qu'a trouvé le technicien ?</legend>${Object.entries(RESULTATS).map(([cle, r], i) => `<label class="option">
      <input type="radio" name="resultat" value="${cle}" ${i === 0 ? "checked" : ""}><span><b>${esc(r.libelle)}</b><small>${esc(r.detail)}</small></span></label>`).join("")}
    </fieldset>
    <div class="champs">
      <label>Cause réelle<select name="cause_reelle" class="champ"><option value="">Non déterminée</option>${Object.entries(CAUSES)
        .map(([code, c]) => `<option value="${code}">${esc(c.libelle)}</option>`).join("")}</select></label>
      <label>Durée d'intervention (h)<input name="duree_h" class="champ texte" type="number" min="0" max="48" step="0.5" value="2" required></label>
    </div>
    <label>Commentaire<textarea name="commentaire" class="champ texte" rows="3" maxlength="2000" placeholder="Ce que le technicien a constaté et fait"></textarea></label>
    <div class="form-pied"><span class="discret">Ce compte rendu est enregistré comme étiquette de l'alerte, pour un prochain réentraînement du modèle.</span>
      <button type="submit" class="btn bleu">Clôturer l'OT</button></div>
    <p class="discret" id="cloture-message" role="alert"></p>
  </form>`;
}

function resume(o) {
  return `<dl class="resume">
    <div><dt>Résultat</dt><dd>${esc(RESULTATS[o.resultat].libelle)} · ${esc(RESULTATS[o.resultat].detail)}</dd></div>
    <div><dt>Cause réelle</dt><dd>${esc(CAUSES[o.cause_reelle]?.libelle ?? "Non déterminée")}</dd></div>
    <div><dt>Durée d'intervention</dt><dd>${nombre(o.duree_h, 1)} h</dd></div>
    ${o.production_preservee ? `<div><dt>Production préservée</dt><dd>${nombre(o.production_preservee)} FCFA</dd></div>` : ""}
    <div><dt>Commentaire</dt><dd>${esc(o.commentaire || "—")}</dd></div>
  </dl>`;
}

function afficherDetail() {
  const o = ordres.find((x) => x.id === choisi);
  if (!o) { $("detail").innerHTML = '<p class="vide">Choisissez un ordre de travail.</p>'; return; }
  $("detail").innerHTML = `<div class="carte-tete haut"><div><h2 class="titre-ot">OT-${o.id} · ${esc(o.nom)} M${esc(o.numero)}</h2>
      <span class="discret">${o.cause_predite ? `Alerte du modèle : ${esc(o.cause_predite.toLowerCase())}` : "Contrôle sans alerte en cours"}</span></div>
    <a class="lien" href="/machines/${esc(o.id_machine)}">Fiche machine ↗</a></div>
    ${etapes(o)}${o.statut === "cloture" ? resume(o) : formulaire(o)}`;
  $("cloture")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const d = new FormData(e.target);
    try {
      const ferme = await envoyer(`/interventions/${o.id}/cloture`, {
        resultat: d.get("resultat"), cause_reelle: d.get("cause_reelle") || null, duree_h: Number(d.get("duree_h")), commentaire: d.get("commentaire"),
      });
      ordres = ordres.map((x) => (x.id === ferme.id ? ferme : x));
      const compteur = document.querySelector(".compteur");
      const restants = ordres.filter((x) => x.statut === "planifie").length;
      if (compteur) restants ? (compteur.textContent = restants) : compteur.remove();
      afficherListe();
      afficherDetail();
    } catch (err) {
      $("cloture-message").textContent = `Clôture impossible : ${err.message}`;
    }
  });
}

$("filtres").addEventListener("click", (e) => {
  const b = e.target.closest("[data-filtre]");
  if (b) { filtre = b.dataset.filtre; afficherListe(); }
});
$("ordres").addEventListener("click", (e) => {
  const b = e.target.closest("[data-ot]");
  if (!b) return;
  choisi = Number(b.dataset.ot);
  history.replaceState(null, "", `?ot=${choisi}`);
  afficherListe();
  afficherDetail();
});
$("recherche").addEventListener("input", afficherListe);
$("technicien").addEventListener("change", (e) => { technicien = e.target.value; afficherListe(); });

async function charger() {
  $("ordres").innerHTML = squelette(200);
  try {
    ordres = await lire("/interventions");
    const noms = Object.fromEntries(ordres.map((o) => [o.technicien, o.technicien_nom]));
    $("technicien").innerHTML = '<option value="">Tous les techniciens</option>'
      + Object.entries(noms).sort((a, b) => a[1].localeCompare(b[1])).map(([id, nom]) => `<option value="${esc(id)}">${esc(nom)}</option>`).join("");
    choisi ??= (ordres.find((o) => o.statut === "planifie") ?? ordres[0])?.id ?? null;
    afficherListe();
    afficherDetail();
  } catch (e) {
    erreur($("ordres"), e, charger);
  }
}
charger();
