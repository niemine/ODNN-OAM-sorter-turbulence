function output_field = angular_spectrum_propagation(input_field, propagation_distance, wavelength, pixel_size, padding, band_limited, k_filter, k_filter_radius)
    % Perform light field propagation using the Angular Spectrum Propagation method.

    % Parameters:
    % input_field: Input field (complex amplitude) at the source plane with shape (n, n).
    % propagation_distance: Distance to propagate the field.
    % wavelength: Wavelength of the wave.
    % pixel_size: Size of each pixel.
    % padding: Whether to pad the input field. Default is true.
    % band_limited: If set to true, the output will be band limited. Default is false.
    % k_filter: Whether to apply a circular k-space filter. Default is false.
    % k_filter_radius: Radius of the circular k-space filter as a fraction of the maximum spatial frequency. Default is 0.25.

    if nargin < 8
        k_filter_radius = 0.25;
    end
    if nargin < 7
        k_filter = false;
    end
    if nargin < 6
        band_limited = false;
    end
    if nargin < 5
        padding = true;
    end
    
    % Padding
    if padding
        pad_size = round(size(input_field, 1));
        input_field = padarray(input_field, [pad_size pad_size], 0, 'both');
    end

    % Wave number and spatial frequency components
    k = 2 * pi / wavelength;
    [n, m] = size(input_field);
    u = fftfreq(n, pixel_size);
    v = fftfreq(m, pixel_size);
    [uu, vv] = meshgrid(u, v);

    gamma = 1 - (wavelength * uu).^2 - (wavelength * vv).^2;
    
    H = exp(1i * k * propagation_distance * sqrt(gamma));
    H(gamma < 0) = 0;

    if band_limited
        delta_u = u(2) - u(1);
        delta_v = v(2) - v(1);
        u_lim = 1 / (sqrt((2 * delta_u * propagation_distance)^2 + 1) * wavelength);
        v_lim = 1 / (sqrt((2 * delta_v * propagation_distance)^2 + 1) * wavelength);
        H = H .* rect_filter(uu, 2 * u_lim) .* rect_filter(vv, 2 * v_lim);
    end

    if k_filter
        H = H .* circular_filter(uu, vv, k_filter_radius);
    end

    as_input_field = fftshift(fft2(fftshift(input_field)));
    output_field = ifftshift(ifft2(ifftshift(as_input_field .* H)));

    if padding
        % Crop the output field
        output_field = output_field(pad_size+1:end-pad_size, pad_size+1:end-pad_size);
    end
end

function u_fil = rect_filter(u, u_lim)
    u_fil = ones(size(u));
    u_fil(u > (u_lim / 2)) = 0;
    u_fil(u < (-u_lim / 2)) = 0;
end

function circ_fil = circular_filter(uu, vv, radius_fraction)
    radius = radius_fraction * max(abs(uu(:)));
    circ_fil = (uu.^2 + vv.^2) <= radius^2;
end

function f = fftfreq(n, d)
    % MATLAB equivalent of numpy.fft.fftshift(numpy.fft.fftfreq)
    if mod(n, 2) == 0
        f = (-n/2:n/2-1)' / (n*d);
    else
        f = (-(n-1)/2:(n-1)/2)' / (n*d);
    end
end
