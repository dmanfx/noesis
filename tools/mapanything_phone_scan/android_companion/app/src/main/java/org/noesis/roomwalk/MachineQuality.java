package org.noesis.roomwalk;

import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.os.Build;
import android.util.Range;
import java.util.ArrayDeque;
import java.util.List;
import org.json.JSONObject;

/** Experimental guidance only: metadata estimates are not measured image sharpness.
 * The capture control thread owns the window. Gyro updates cross threads atomically. */
final class MachineQuality {
    private static final long WINDOW_NS = 2_000_000_000L;
    private static final long GYRO_MAX_AGE_NS = 100_000_000L;
    private static final double MAX_BLUR_RAD = 0.001;
    private static final long[] SHUTTERS = {1_000_000L, 2_000_000L, 4_000_000L, 8_000_000L};
    private static final class Gyro {
        final long time; final double speed;
        Gyro(long time, double speed) { this.time = time; this.speed = speed; }
    }
    private volatile Gyro gyro;
    private static final class Sample {
        final long time; final boolean focusKnown, focusGood, motionKnown, motionGood;
        Sample(long time, boolean focusKnown, boolean focusGood, boolean motionKnown, boolean motionGood) {
            this.time=time; this.focusKnown=focusKnown; this.focusGood=focusGood;
            this.motionKnown=motionKnown; this.motionGood=motionGood;
        }
    }
    private final ArrayDeque<Sample> samples = new ArrayDeque<>();
    private long exposureNs, lastTime, requestedNs, lastChangeNs;
    private int iso;
    private boolean prioritySupported;
    private Range<Long> exposureRange;

    void gyro(long timestamp, float[] v) {
        if (v.length < 3) return;
        double speed = Math.sqrt((double)v[0]*v[0]+(double)v[1]*v[1]+(double)v[2]*v[2]);
        if (Double.isFinite(speed)) gyro = new Gyro(timestamp,speed);
    }
    static boolean contains(int[] a, int wanted) {
        if(a!=null) for(int x:a) if(x==wanted) return true;
        return false;
    }
    static void preferPhotoAf(CaptureRequest.Builder request, CameraCharacteristics c) {
        List<CaptureRequest.Key<?>> keys=c.getAvailableCaptureRequestKeys();
        if(keys!=null && keys.contains(CaptureRequest.CONTROL_AF_MODE)
                && contains(c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES), CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE))
            request.set(CaptureRequest.CONTROL_AF_MODE,CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
    }
    static boolean supportsPriority(CameraCharacteristics c) {
        if(Build.VERSION.SDK_INT<36) return false;
        List<CaptureRequest.Key<?>> keys=c.getAvailableCaptureRequestKeys();
        Range<Long> range=c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
        return keys!=null && range!=null && keys.contains(CaptureRequest.CONTROL_AE_PRIORITY_MODE)
                && keys.contains(CaptureRequest.SENSOR_EXPOSURE_TIME)
                && contains(c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_PRIORITY_MODES),
                    CaptureRequest.CONTROL_AE_PRIORITY_MODE_SENSOR_EXPOSURE_TIME_PRIORITY);
    }
    void initial(CaptureRequest.Builder request, CameraCharacteristics c) {
        preferPhotoAf(request,c);
        prioritySupported=supportsPriority(c);
        if(prioritySupported) {
            exposureRange=c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
            requestedNs=exposureRange.clamp(4_000_000L);
            request.set(CaptureRequest.CONTROL_AE_PRIORITY_MODE,
                    CaptureRequest.CONTROL_AE_PRIORITY_MODE_SENSOR_EXPOSURE_TIME_PRIORITY);
            request.set(CaptureRequest.SENSOR_EXPOSURE_TIME,requestedNs);
        }
    }
    void observe(Long time, Long exposure, Integer sensitivity, Integer af, Integer lens) {
        if(time==null || time<=lastTime) return;
        lastTime=time; exposureNs=exposure==null?0:exposure; iso=sensitivity==null?0:sensitivity;
        boolean fk=af!=null && (af==CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED
                || af==CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
                || af==CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN
                || af==CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN
                || af==CaptureResult.CONTROL_AF_STATE_PASSIVE_UNFOCUSED
                || af==CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED);
        boolean fg=fk && (af==CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED
                || af==CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED)
                && (lens==null || lens==CaptureResult.LENS_STATE_STATIONARY);
        Gyro g=gyro;
        boolean mk=g!=null && Math.abs(g.time-time)<=GYRO_MAX_AGE_NS && exposureNs>0;
        boolean mg=mk && g.speed*exposureNs/1e9<=MAX_BLUR_RAD;
        samples.addLast(new Sample(time,fk,fg,mk,mg));
        trim(time);
    }
    private void trim(long time) {
        while(!samples.isEmpty() && (time-samples.peekFirst().time>WINDOW_NS || samples.size()>240)) samples.removeFirst();
    }
    /** Quantize, clamp and rate limit changes. AE continues to manage ISO. */
    static long targetExposure(double speed, boolean highIso) {
        if(!Double.isFinite(speed) || speed<0) return 4_000_000L;
        double target=MAX_BLUR_RAD/Math.max(speed,0.001)*1e9;
        long chosen=SHUTTERS[0];
        for(long s:SHUTTERS) if(s<=target) chosen=s;
        // Don't further shorten in darkness when essentially stationary.
        if(highIso && speed<0.12) chosen=8_000_000L;
        return chosen;
    }
    boolean adapt(CaptureRequest.Builder request,long now) {
        Gyro g=gyro;
        if(!prioritySupported || g==null || Math.abs(now-g.time)>GYRO_MAX_AGE_NS
                || now-lastChangeNs<500_000_000L) return false;
        long next=exposureRange.clamp(targetExposure(g.speed,iso>=1600));
        if(next==requestedNs) return false;
        request.set(CaptureRequest.SENSOR_EXPOSURE_TIME,next);
        requestedNs=next; lastChangeNs=now; return true;
    }
    JSONObject snapshot(long now) {
        trim(now);
        int fk=0,fg=0,mk=0,mg=0,both=0,good=0;
        for(Sample s:samples) {
            if(s.focusKnown)fk++; if(s.focusGood)fg++;
            if(s.motionKnown)mk++; if(s.motionGood)mg++;
            if(s.focusKnown&&s.motionKnown){both++;if(s.focusGood&&s.motionGood)good++;}
        }
        double known=samples.size()==0?0:(double)both/samples.size();
        double seconds=samples.size()<2?0:(samples.peekLast().time-samples.peekFirst().time)/1e9;
        String advice="Collecting focus and motion evidence";
        if(mk>=3 && (double)mg/mk<0.8) advice="Slow down / turn gently";
        else if(fk>=3 && (double)fg/fk<0.8) advice="Hold briefly for focus";
        else if(iso>=1600) advice="More light recommended";
        else if(both>=3 && known>=0.8) advice="Maintain current pace";
        JSONObject o=new JSONObject();
        try {
            o.put("sample_count",samples.size()).put("known_fraction",known)
             .put("focus_percent",fk==0?JSONObject.NULL:100.0*fg/fk)
             .put("motion_percent",mk==0?JSONObject.NULL:100.0*mg/mk)
             .put("metadata_good_percent",both<3||known<0.8?JSONObject.NULL:100.0*good/both)
             .put("estimated_usable_camera_fps",both<3||known<0.8||seconds<=0?JSONObject.NULL:
                    (samples.size()-1)/seconds*((double)good/both))
             .put("exposure_ns",exposureNs).put("iso",iso).put("requested_exposure_ns",requestedNs)
             .put("shutter_priority_supported",prioritySupported).put("advice",advice);
        } catch(org.json.JSONException impossible) { throw new IllegalStateException(impossible); }
        return o;
    }
}
