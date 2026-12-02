import logging

import numpy as np
import sounddevice as sd

# Campioni per blocco nella decodifica della traccia audio
_DECODE_CHUNK = 50000


class AudioPlayer:
    """
    Classe per la riproduzione sincronizzata dell'audio di un video.

    L'audio segue il video: run_playback comunica il tempo del frame mostrato e il
    callback dello stream salta a quel tempo quando lo scarto supera la tolleranza.

    Attributes:
        video_path (str): Percorso del file video
        _pending_seek (float | None): Risincronizzazione pendente, applicata dal callback
        _paused (bool): In pausa il callback emette silenzio senza avanzare audio_time
        underflows (int): Numero di callback con status non vuoto (underflow/overflow)
        audio_time (float): Tempo corrente di riproduzione audio in secondi
        sync_tolerance (float): Tolleranza di sincronizzazione in secondi
        initialized (bool): Indica se l'audio è stato inizializzato
    """

    def __init__(self, video_path):
        """
        Inizializza il player audio.

        Args:
            video_path (str): Percorso del file video
        """
        self.video_path = video_path
        self._pending_seek = None
        self._paused = False
        self.underflows = 0
        self.audio_time = 0.0
        self.sync_tolerance = 0.1  # 100ms di tolleranza per la sincronizzazione
        self.logger = logging.getLogger('AudioPlayer')
        self.stream = None
        self.audio_array = None
        self.samplerate = 0
        self.initialized = False

    def load_array(self, samples, samplerate):
        """
        Carica i campioni audio in memoria.

        Converte in float32 C-contiguo; mono viene duplicato su 2 canali e
        più di 2 canali vengono mediati su 2 canali.

        Args:
            samples (numpy.ndarray): Campioni di forma (n,) o (n, canali)
            samplerate (int): Frequenza di campionamento in Hz
        """
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = np.repeat(arr.mean(axis=1, keepdims=True), 2, axis=1)
        self.audio_array = np.ascontiguousarray(arr, dtype=np.float32)
        self.samplerate = int(samplerate)
        self.initialized = True

    def initialize(self):
        """
        Inizializza l'audio estraendolo dal video.

        Estrae la traccia audio dal video usando moviepy e la prepara per la riproduzione
        con sounddevice.

        Returns:
            bool: True se l'inizializzazione è avvenuta con successo, False altrimenti
        """
        video_clip = None
        try:
            from moviepy import VideoFileClip

            self.logger.info(f"Estrazione audio da {self.video_path}")
            video_clip = VideoFileClip(self.video_path)

            audio_clip = video_clip.audio
            if audio_clip is None:
                self.logger.warning("Il video non contiene audio")
                return False

            samplerate = audio_clip.fps
            # A blocchi in float32: to_soundarray() terrebbe in memoria l'intera traccia in float64.
            # shortcut: la traccia resta tutta in RAM (~1,3 GB/ora a 48 kHz stereo), passare allo streaming per video molto lunghi
            samples = np.concatenate([np.asarray(chunk, dtype=np.float32)
                                      for chunk in audio_clip.iter_chunks(chunksize=_DECODE_CHUNK)])
            duration = audio_clip.duration
            self.load_array(samples, samplerate)
            self.logger.info(f"Audio estratto: {self.samplerate} Hz, durata: {duration} sec")
            return True
        except Exception as e:
            self.logger.error(f"Errore nell'inizializzazione dell'audio: {e}")
            return False
        finally:
            if video_clip is not None:
                try:
                    video_clip.close()
                except Exception as e:
                    self.logger.warning(f"Errore nella chiusura del video: {e}")

    def _audio_callback(self, outdata, frames, time_info, status):
        """
        Callback per il sounddevice stream (eseguito sul thread audio).

        Applica l'eventuale risincronizzazione pendente, copia i campioni e
        avanza audio_time. Oltre la fine dell'audio emette silenzio: al loop
        del video è update_video_time a riportare l'audio all'inizio.
        Non registra log né restituisce mai CallbackStop.

        Args:
            outdata (numpy.ndarray): Buffer di output per i dati audio
            frames (int): Numero di frame da fornire
            time_info (dict): Informazioni sul tempo
            status (CallbackFlags): Stato della riproduzione
        """
        if status:
            self.underflows += 1

        audio = self.audio_array
        if audio is None:
            outdata.fill(0)
            return
        total = len(audio)
        if total == 0:
            outdata.fill(0)
            return

        seek = self._pending_seek
        if seek is not None:
            self._pending_seek = None
            self.audio_time = seek

        if self._paused:
            # In pausa: silenzio e audio_time fermo (il seek pendente resta applicato).
            outdata.fill(0)
            return

        # Oltre la fine dell'audio (audio più corto del video): silenzio, senza
        # ripartire dall'inizio, finché un seek non torna sotto la durata.
        # audio_time segue il video, così non si generano seek a ogni frame.
        pos = int(self.audio_time * self.samplerate)
        n = max(0, min(frames, total - pos))
        outdata[:n] = audio[pos:pos + n]
        outdata[n:] = 0
        self.audio_time += frames / self.samplerate

    def start(self):
        """
        Avvia la riproduzione dell'audio.

        Inizializza l'audio se non è già stato fatto e apre lo stream di sounddevice
        (il callback gira sul thread audio della libreria).

        Returns:
            bool: True se l'avvio è avvenuto con successo, False altrimenti
        """
        if not self.initialized and not self.initialize():
            self.logger.warning("Audio non disponibile o non inizializzato")
            return False

        try:
            self.stream = sd.OutputStream(samplerate=self.samplerate, channels=2, callback=self._audio_callback)
            self.stream.start()
        except Exception as e:
            self.logger.error(f"Errore nella riproduzione audio: {e}")
            self.stop()
            return False
        self.logger.info("Riproduzione audio avviata")
        return True

    def update_video_time(self, current_time):
        """
        Aggiorna il tempo di riproduzione video e gestisce la sincronizzazione.

        Confronta il tempo video con il tempo audio e registra una risincronizzazione
        pendente quando necessario.

        Args:
            current_time (float): Tempo corrente di riproduzione video in secondi
        """
        # Richiede una risincronizzazione (applicata dal callback) se la differenza è significativa
        if abs(self.audio_time - current_time) > self.sync_tolerance:
            self._pending_seek = current_time

    def set_paused(self, paused):
        """
        Mette in pausa o riprende l'audio.

        Il flag è letto dal callback sul thread audio (assegnazione atomica,
        come per _pending_seek): in pausa il callback emette silenzio.

        Args:
            paused (bool): True per mettere in pausa, False per riprendere
        """
        self._paused = bool(paused)

    def seek(self, t):
        """
        Sposta subito l'audio al tempo indicato, anche sotto sync_tolerance.

        Args:
            t (float): Tempo di destinazione in secondi
        """
        self._pending_seek = t

    def stop(self):
        """Ferma la riproduzione e rilascia stream e campioni (idempotente)."""
        stream, self.stream = self.stream, None
        if stream is not None:
            self.logger.info("Arresto riproduzione audio")
            if self.underflows:
                self.logger.warning(f"Underflow/overflow audio: {self.underflows}")
            try:
                stream.abort()  # senza attendere lo svuotamento dei buffer
                stream.close()
            except Exception as e:
                self.logger.error(f"Errore durante la chiusura dello stream audio: {e}")
        self.audio_array = None
        self.initialized = False
