"""Clients LLM interchangeables. Un client = une méthode `generer(systeme, utilisateur) -> str`."""
import os
import time


class ErreurLLM(RuntimeError):
    """Erreur côté LLM (clé absente, service injoignable, réponse vide...)."""


class LLM:
    def generer(self, systeme: str, utilisateur: str) -> str:
        raise NotImplementedError


# Variable d'environnement qui porte la clé de chaque fournisseur (seul son NOM est affiché, jamais sa valeur)
VARIABLES_CLE = {"anthropic": "ANTHROPIC_API_KEY", "groq": "GROQ_API_KEY"}


def verifier_cle(config_llm: dict) -> None:
    """Lève ErreurLLM si la clé du fournisseur configuré est absente. N'appelle pas le fournisseur."""
    variable = VARIABLES_CLE.get(config_llm["fournisseur"])
    if variable and not os.environ.get(variable, "").strip():
        raise ErreurLLM(f"Clé du fournisseur absente : définir la variable d'environnement {variable} (fichier .env).")


class LLMAnthropic(LLM):
    def __init__(self, modele: str, max_tokens: int = 700, temperature: float = 0.2, delai: float = 60):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ErreurLLM("Variable d'environnement ANTHROPIC_API_KEY absente.")
        try:
            import anthropic
        except ImportError as e:
            raise ErreurLLM("Le paquet « anthropic » n'est pas installé : pip install anthropic") from e
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(timeout=delai)
        self.modele, self.max_tokens, self.temperature = modele, max_tokens, temperature

    def generer(self, systeme, utilisateur):
        try:
            rep = self._client.messages.create(
                model=self.modele,
                max_tokens=self.max_tokens,
                system=systeme,
                messages=[{"role": "user", "content": utilisateur}],
            )
        except self._anthropic.APIError as e:
            raise ErreurLLM(f"Erreur de l'API Anthropic : {e}") from e
        texte = "".join(b.text for b in rep.content if getattr(b, "type", "") == "text").strip()
        if not texte:
            raise ErreurLLM("Réponse vide du modèle.")
        return texte


class LLMGroq(LLM):
    """Groq : API compatible OpenAI (https://console.groq.com). Clé dans la variable GROQ_API_KEY.

    Une erreur passagère (limite de débit 429, 502, 503 ou coupure réseau) déclenche UNE nouvelle tentative
    après une courte attente ; pas davantage, pour ne pas allonger l'attente de l'utilisateur."""

    CODES_PASSAGERS = (429, 502, 503)
    ATTENTE_SECONDES = 1.5

    def __init__(self, modele: str, max_tokens: int = 700, temperature: float = 0.2, delai: float = 60,
                 url: str = "https://api.groq.com/openai/v1"):
        cle = os.environ.get("GROQ_API_KEY")
        if not cle:
            raise ErreurLLM("Variable d'environnement GROQ_API_KEY absente.")
        self._cle, self.url = cle, url.rstrip("/")
        self.modele, self.max_tokens, self.temperature, self.delai = modele, max_tokens, temperature, delai

    def generer(self, systeme, utilisateur):
        import httpx
        corps = {
            "model": self.modele,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": systeme}, {"role": "user", "content": utilisateur}],
        }
        try:
            for tentative in (1, 2):
                try:
                    rep = httpx.post(f"{self.url}/chat/completions", json=corps, timeout=self.delai,
                                     headers={"Authorization": f"Bearer {self._cle}"})
                    rep.raise_for_status()
                    break
                except (httpx.HTTPStatusError, httpx.TransportError) as e:
                    # Un délai dépassé n'est pas retenté : l'utilisateur a déjà attendu `delai` secondes
                    passagere = (e.response.status_code in self.CODES_PASSAGERS
                                 if isinstance(e, httpx.HTTPStatusError)
                                 else not isinstance(e, httpx.TimeoutException))
                    if tentative == 2 or not passagere:
                        raise
                    time.sleep(self.ATTENTE_SECONDES)
            texte = rep.json()["choices"][0]["message"]["content"].strip()
        except httpx.HTTPStatusError as e:
            raise ErreurLLM(f"Groq a refusé la requête (code {e.response.status_code}) : {e.response.text[:200]}") from e
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise ErreurLLM(f"Groq injoignable ou réponse invalide : {e}") from e
        if not texte:
            raise ErreurLLM("Réponse vide du modèle.")
        return texte


def creer_llm(config_llm: dict) -> LLM:
    f = config_llm["fournisseur"]
    t, d = config_llm.get("temperature", 0.2), config_llm.get("delai_secondes", 60)
    if f == "anthropic":
        c = config_llm["anthropic"]
        return LLMAnthropic(c["modele"], c.get("max_tokens", 700), t, d)
    if f == "groq":
        c = config_llm["groq"]
        return LLMGroq(c["modele"], c.get("max_tokens", 700), t, d)
    raise ValueError(f"Fournisseur LLM inconnu : {f!r} (groq | anthropic)")
